from .data_common import *

import re
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from tqdm import tqdm


def arc_prompt(
    question: str,
    choice_labels: List[str],
    choice_texts: List[str],
    chat_template: bool = False,
):
    assert len(choice_labels) == len(choice_texts), "choices.label and choices.text must align"

    options_block = "\n".join([f"{lab}: {txt}" for lab, txt in zip(choice_labels, choice_texts)])
    answer_format = "/".join(choice_labels)

    if chat_template:
        messages = [
            {
                "role": "system",
                "content": (
                    "Choose the correct option for the multiple-choice question. "
                    "Respond with only the option label."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Options:\n{options_block}\n\n"
                    f"Answer format: {answer_format}"
                ),
            },
        ]
        return messages

    system_part = (
        "system: Choose the correct option for the multiple-choice question. "
        "Respond with only the option label."
    )
    user_part = (
        f"user: Question: {question}\n\n"
        f"Options:\n{options_block}\n\n"
        f"Answer format: {answer_format}"
    )
    assistant_part = "assistant: The correct answer is "
    return f"{system_part}\n\n{user_part}\n\n{assistant_part}"


def _arc_example_to_prompt_and_gold(ex, chat_template: bool = False):
    gold = str(ex["answerKey"]).strip()

    labels = list(ex["choices"]["label"])
    texts = list(ex["choices"]["text"])

    if chat_template:
        messages = arc_prompt(ex["question"], labels, texts, chat_template=True)
        messages.append({"role": "assistant", "content": gold})
        return messages, gold

    prompt = arc_prompt(ex["question"], labels, texts, chat_template=False)
    return prompt, gold


def get_train_dataloader(tokenizer, config: Dict, subset: str = "ARC-Challenge"):
    train_dataset = load_dataset("allenai/ai2_arc", subset)["train"]

    collator = GenericSFTCollator(
        tokenizer=tokenizer,
        example_to_prompt_and_gold=_arc_example_to_prompt_and_gold,
        max_length=config.get("max_length", 1024),
    )

    g = torch.Generator()
    g.manual_seed(int(config.get("seed", 0)))

    return DataLoader(
        train_dataset,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


def get_eval_dataloader(tokenizer, config: Dict, subset: str = "ARC-Challenge", split: str = "validation"):
    ds = load_dataset("allenai/ai2_arc", subset)[split]

    collator = GenericSFTCollator(
        tokenizer=tokenizer,
        example_to_prompt_and_gold=_arc_example_to_prompt_and_gold,
        max_length=config.get("max_length", 1024),
    )

    return DataLoader(
        ds,
        batch_size=int(config.get("eval_batch_size", config.get("train_batch_size", 32))),
        shuffle=False,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


_ANS_LETTER_STRICT = re.compile(r"^(?:\s*[\(\[]?\s*)([A-E])(?:\s*[\)\].,:-]|\s|$)", re.IGNORECASE)
_ANS_HINTED = re.compile(r"\b(?:answer|option|choice)\s*[:\-]?\s*([A-E])\b", re.IGNORECASE)
_ANY_LETTER = re.compile(r"\b([A-E])\b", re.IGNORECASE)
_ANY_NUMBER = re.compile(r"\b([1-5])\b")


def _normalize_arc_pred(text: Optional[str], valid_labels: List[str]) -> Optional[str]:
    if text is None:
        return None
    t = text.strip()
    if not t:
        return None

    valid_set = {v.upper() for v in valid_labels}

    for rgx in (_ANS_HINTED, _ANS_LETTER_STRICT, _ANY_LETTER):
        m = rgx.search(t)
        if m:
            lab = m.group(1).upper()
            return lab if lab in valid_set else None

    m = _ANY_NUMBER.search(t)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(valid_labels):
            return valid_labels[idx].upper()

    return None


@torch.no_grad()
def compute_arc_accuracy(
    model,
    tokenizer,
    batch_size: int = 32,
    subset: str = "ARC-Challenge",
    split: str = "test",
    max_new_tokens: int = 8,
    max_length: int = 1024,
    use_logprob: bool = True,
) -> float:
    dataset = load_dataset("allenai/ai2_arc", subset)[split]

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    use_chat_template = hasattr(tokenizer, "apply_chat_template")

    prompts: List[str] = []
    golds: List[str] = []
    valid_labels_list: List[List[str]] = []

    for ex in dataset:
        gold = str(ex["answerKey"]).strip().upper()
        labels = list(ex["choices"]["label"])
        texts = list(ex["choices"]["text"])

        if use_chat_template:
            messages = arc_prompt(ex["question"], labels, texts, chat_template=True)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = arc_prompt(ex["question"], labels, texts, chat_template=False)

        prompts.append(prompt)
        golds.append(gold)
        valid_labels_list.append(labels)

    correct = 0
    evaluated = 0

    for i in tqdm(range(0, len(prompts), batch_size), desc=f"Evaluating {subset}/{split}"):
        batch_prompts = prompts[i : i + batch_size]
        batch_golds = golds[i : i + batch_size]
        batch_valids = valid_labels_list[i : i + batch_size]

        if use_logprob:
            for prompt, gold, valids in zip(batch_prompts, batch_golds, batch_valids):
                choices = [format_label_for_prompt(prompt, lab) for lab in valids]
                pred_label, _ = select_best_choice(
                    prompt, choices, model, tokenizer
                )
                pred = pred_label.strip().upper()
                evaluated += 1
                correct += int(pred == gold)
        else:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            gen = model.generate(
                **enc,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )

            if getattr(model.config, "is_encoder_decoder", False):
                decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            else:
                input_len = enc["input_ids"].shape[1]
                decoded = tokenizer.batch_decode(gen[:, input_len:], skip_special_tokens=True)

            for out_new, gold, valids in zip(decoded, batch_golds, batch_valids):
                pred = _normalize_arc_pred(out_new, valids)
                evaluated += 1
                correct += int(pred == gold)

    acc = float(correct / evaluated) if evaluated > 0 else 0.0
    print("ACC:", acc)
    return acc
