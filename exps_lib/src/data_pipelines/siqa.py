from .data_common import *

import re
import torch

from tqdm import tqdm
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from datasets import load_dataset


def siqa_prompt(
    context: str,
    question: str,
    answerA: str,
    answerB: str,
    answerC: str,
    chat_template: bool = False,
) -> tuple:
    if chat_template:
        messages = [
            {
                "role": "system",
                "content": "Please choose the correct answer to the question based on the context provided. Follow the answer format, full answer not needed.",
            },
            {
                "role": "user",
                "content": f"Context: {context}\n\nQuestion: {question}\n\nA: {answerA}\n\nB: {answerB}\n\nC: {answerC}\n\nAnswer format: A/B/C",
            },
        ]
        return messages

    system_part = (
        "system: Please choose the correct answer to the question based on the context provided. Follow the answer format, full answer not needed."
    )
    user_part = (
        f"user: Context: {context}\n\nQuestion: {question}\n\n"
        f"A: {answerA}\n\nB: {answerB}\n\nC: {answerC}\n\n"
        f"Answer format: A/B/C"
    )
    assistant_part = "assistant: The correct answer is "
    return f"{system_part}\n\n{user_part}\n\n{assistant_part}"


def siqa_label_text(label: str) -> str:
    label_map = {"1": "A", "2": "B", "3": "C"}
    return label_map.get(str(label))


def _example_to_prompt_and_gold(ex, chat_template: bool = False):
    gold = siqa_label_text(ex["label"])

    if chat_template:
        messages = siqa_prompt(
            ex["context"],
            ex["question"],
            ex["answerA"],
            ex["answerB"],
            ex["answerC"],
            chat_template=True,
        )
        messages.append({"role": "assistant", "content": gold})
        return messages, gold

    prompt = siqa_prompt(
        ex["context"],
        ex["question"],
        ex["answerA"],
        ex["answerB"],
        ex["answerC"],
        chat_template=False,
    )
    return prompt, gold


def get_train_dataloader(tokenizer, config):
    train_dataset = load_dataset("allenai/social_i_qa")["train"]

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


_ANSWER_RE = re.compile(r"\b(answer\s*[abc])\b", re.IGNORECASE)
_LETTER_RE = re.compile(r"\b([abc])\b", re.IGNORECASE)


def _normalize_answer(text):
    if text is None:
        return None
    t = text.strip().lower()

    m2 = _LETTER_RE.search(t)
    if m2:
        letter = m2.group(1).lower()
        if letter == "a":
            return "A"
        elif letter == "b":
            return "B"
        elif letter == "c":
            return "C"

    return None


@torch.no_grad()
def compute_siqa_accuracy(
    model,
    tokenizer,
    batch_size=32,
    max_new_tokens=10,
    use_logprob: bool = True,
):
    dataset = load_dataset("allenai/social_i_qa")["validation"]

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    use_chat_template = hasattr(tokenizer, "apply_chat_template")

    prompts = []
    golds = []

    for ex in dataset:
        gold = siqa_label_text(ex["label"])

        if use_chat_template:
            messages = siqa_prompt(
                ex["context"],
                ex["question"],
                ex["answerA"],
                ex["answerB"],
                ex["answerC"],
                chat_template=True,
            )
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            if "prompt" in ex:
                prompt = ex["prompt"]
            else:
                prompt = siqa_prompt(
                    ex["context"],
                    ex["question"],
                    ex["answerA"],
                    ex["answerB"],
                    ex["answerC"],
                    chat_template=False,
                )

        prompts.append(prompt)
        golds.append(gold)

    correct = 0
    evaluated = 0

    for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating SIQA"):
        batch_prompts = prompts[i : i + batch_size]
        batch_golds = golds[i : i + batch_size]

        if use_logprob:
            for prompt, gold in zip(batch_prompts, batch_golds):
                choices = [
                    format_label_for_prompt(prompt, "A"),
                    format_label_for_prompt(prompt, "B"),
                    format_label_for_prompt(prompt, "C"),
                ]
                pred_label, _ = select_best_choice(
                    prompt,
                    choices,
                    model,
                    tokenizer,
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

    acc = correct / evaluated if evaluated > 0 else 0.0
    print("ACC:", acc)
    return float(acc)
