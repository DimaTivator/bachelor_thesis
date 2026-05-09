from .data_common import *

import re
import torch

from tqdm import tqdm
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from datasets import load_dataset


def obqa_prompt(
    question_stem: str,
    choices_text: list,
    choices_label: list,
    chat_template: bool = False,
) -> tuple:
    choices_formatted = "\n".join(
        [f"{label}: {text}" for label, text in zip(choices_label, choices_text)]
    )

    if chat_template:
        messages = [
            {
                "role": "system",
                "content": "Please choose the correct answer for the given question. Follow the answer format, full answer not needed.",
            },
            {
                "role": "user",
                "content": f"Question: {question_stem}\n\n{choices_formatted}\n\nAnswer format: A/B/C/D",
            },
        ]
        return messages

    system_part = "system: Please choose the correct answer for the given question. Follow the answer format, full answer not needed."
    user_part = f"user: Question: {question_stem}\n\n{choices_formatted}\n\nAnswer format: A/B/C/D"
    assistant_part = "assistant: The correct answer is "
    return f"{system_part}\n\n{user_part}\n\n{assistant_part}"


def obqa_label_text(answerKey: str) -> str:
    """Convert answer key to text format."""
    return str(answerKey).upper()


def _example_to_prompt_and_gold(ex, chat_template: bool = False):
    gold = obqa_label_text(ex["answerKey"])

    if chat_template:
        messages = obqa_prompt(
            ex["question_stem"],
            ex["choices"]["text"],
            ex["choices"]["label"],
            chat_template=True,
        )
        messages.append({"role": "assistant", "content": gold})
        return messages, gold

    prompt = obqa_prompt(
        ex["question_stem"],
        ex["choices"]["text"],
        ex["choices"]["label"],
        chat_template=False,
    )
    return prompt, gold


def get_train_dataloader(tokenizer, config):
    train_dataset = load_dataset("allenai/openbookqa", "main")["train"]

    collator = GenericSFTCollator(
        tokenizer=tokenizer,
        example_to_prompt_and_gold=_example_to_prompt_and_gold,
        max_length=1024
    )

    g = torch.Generator()
    g.manual_seed(config["seed"])

    return DataLoader(
        train_dataset,
        batch_size=config["train_batch_size"],
        shuffle=True,
        generator=g,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


_LETTER_RE = re.compile(r"\b([abcd])\b", re.IGNORECASE)


def _normalize_answer(text):
    if text is None:
        return None
    t = text.strip().upper()

    if t and t[0] in ["A", "B", "C", "D"]:
        return t[0]

    m = _LETTER_RE.search(text)
    if m:
        return m.group(1).upper()

    return None


@torch.no_grad()
def compute_obqa_accuracy(
    model,
    tokenizer,
    batch_size=32,
    max_new_tokens=5,
    use_logprob: bool = True,
):
    """Compute accuracy on OBQA validation set."""
    dataset = load_dataset("allenai/openbookqa", "main")["validation"]

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    use_chat_template = hasattr(tokenizer, "apply_chat_template")

    prompts = []
    golds = []
    valid_labels_list = []

    for ex in dataset:
        gold = obqa_label_text(ex["answerKey"])

        if use_chat_template:
            messages = obqa_prompt(
                ex["question_stem"],
                ex["choices"]["text"],
                ex["choices"]["label"],
                chat_template=True,
            )
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            if "prompt" in ex:
                prompt = ex["prompt"]
            else:
                prompt = obqa_prompt(
                    ex["question_stem"],
                    ex["choices"]["text"],
                    ex["choices"]["label"],
                    chat_template=False,
                )

        prompts.append(prompt)
        golds.append(gold)
        valid_labels_list.append(list(ex["choices"]["label"]))

    correct = 0
    evaluated = 0

    for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating OBQA"):
        batch_prompts = prompts[i : i + batch_size]
        batch_golds = golds[i : i + batch_size]

        if use_logprob:
            batch_valids = valid_labels_list[i : i + batch_size]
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
                max_length=1024,
            ).to(device)

            gen = model.generate(
                **enc,
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )

            input_len = enc["input_ids"].shape[1]
            new_tokens = gen[:, input_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            for out_new, gold in zip(decoded, batch_golds):
                pred = _normalize_answer(out_new)
                evaluated += 1
                correct += int(pred == gold)

    acc = float(correct / evaluated) if evaluated else 0.0
    print("ACC:", acc)
    return acc
