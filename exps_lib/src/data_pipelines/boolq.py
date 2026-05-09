from .data_common import *

import sys
import re
import torch

from tqdm import tqdm
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from datasets import load_dataset


def boolq_prompt(passage: str, question: str, chat_template: bool = False) -> tuple:
    if chat_template:
        messages = [
            {
                "role": "system",
                "content": "Please answer the following question with True or False. Follow the answer format, full answer not needed.",
            },
            {
                "role": "user",
                "content": f"Question: {question}\nPassage: {passage}\nAnswer format: True/False",
            },
        ]
        return messages

    system_part = (
        "system: Please answer the following question with True or False. "
        "Follow the answer format, full answer not needed."
    )
    user_part = (
        f"user: Question: {question}\nPassage: {passage}\nAnswer format: True/False"
    )
    assistant_part = "assistant: The correct answer is "
    return f"{system_part}\n\n{user_part}\n\n{assistant_part}"


def boolq_label_text(answer_bool: bool) -> str:
    return "True" if bool(answer_bool) else "False"


def _example_to_prompt_and_gold(ex, chat_template: bool = False):
    gold = boolq_label_text(ex["answer"])

    if chat_template:
        messages = boolq_prompt(ex["passage"], ex["question"], chat_template=True)
        messages.append({"role": "assistant", "content": gold})
        return messages, gold

    prompt = boolq_prompt(ex["passage"], ex["question"], chat_template=False)
    return prompt, gold


def get_train_dataloader(tokenizer, config):
    train_dataset = load_dataset("google/boolq")["train"]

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


_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_TRUEFALSE_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)

def _normalize_yesno(text):
    if text is None:
        return None
    t = text.strip().lower()

    m = _TRUEFALSE_RE.search(t)
    if m:
        return "True" if m.group(1).lower() == "true" else "False"

    # accept yes/no as synonyms
    m2 = _YESNO_RE.search(t)
    if m2:
        return "True" if m2.group(1).lower() == "yes" else "False"

    return None


@torch.no_grad()
def compute_boolq_accuracy(
    model,
    tokenizer,
    batch_size=32,
    max_new_tokens=10,
    use_logprob=True,
):
    dataset = load_dataset("google/boolq")["validation"]

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    use_chat_template = hasattr(tokenizer, "apply_chat_template")

    prompts = []
    golds = []

    for ex in dataset:
        gold = boolq_label_text(ex["answer"])

        if use_chat_template:
            messages = boolq_prompt(ex["passage"], ex["question"], chat_template=True)
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            if "prompt" in ex:
                prompt = ex["prompt"]
            else:
                prompt = boolq_prompt(
                    ex["passage"], ex["question"], chat_template=False
                )

        prompts.append(prompt)
        golds.append(gold)

    correct = 0
    evaluated = 0

    for i in tqdm(range(0, len(prompts), batch_size)):
        batch_prompts = prompts[i : i + batch_size]
        batch_golds = golds[i : i + batch_size]

        if use_logprob:
            for prompt, gold in zip(batch_prompts, batch_golds):
                choices = [
                    format_label_for_prompt(prompt, "True"),
                    format_label_for_prompt(prompt, "False"),
                ]
                pred_label, _ = select_best_choice(
                    prompt, choices, model, tokenizer
                )
                pred = pred_label.strip()
                evaluated += 1
                correct += int(pred == gold)
        else:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
                add_special_tokens=False,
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
                print(out_new)
                pred = _normalize_yesno(out_new)
                evaluated += 1
                correct += int(pred == gold)

    acc = correct / evaluated if evaluated > 0 else 0.0
    print("ACC:", acc)
    return float(acc)
