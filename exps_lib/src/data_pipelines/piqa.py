from .data_common import *

import re
import torch

from tqdm import tqdm
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from datasets import load_dataset


def piqa_prompt(goal: str, sol1: str, sol2: str, chat_template: bool = False) -> tuple:
    """Create prompt for PIQA task."""
    if chat_template:
        messages = [
            {
                "role": "system",
                "content": "Please choose the correct solution to the question. Follow the answer format, full answer not needed.",
            },
            {
                "role": "user",
                "content": f"Question: {goal}\n\nSolution 1: {sol1}\n\nSolution 2: {sol2}\n\nAnswer format: Solution 1/Solution 2",
            },
        ]
        return messages

    system_part = "system: Please choose the correct solution to the question. Follow the answer format, full answer not needed."
    user_part = f"user: Goal: {goal}\n\nSolution 1: {sol1}\n\nSolution 2: {sol2}\n\nAnswer format: Solution 1/Solution 2"
    assistant_part = "assistant: The correct answer is "
    return f"{system_part}\n\n{user_part}\n\n{assistant_part}"


def piqa_label_text(label: int) -> str:
    return "Solution 1" if label == 0 else "Solution 2"


def _example_to_prompt_and_gold(ex, chat_template: bool = False):
    gold = piqa_label_text(ex["label"])

    if chat_template:
        messages = piqa_prompt(ex["goal"], ex["sol1"], ex["sol2"], chat_template=True)
        messages.append({"role": "assistant", "content": gold})
        return messages, gold

    prompt = piqa_prompt(ex["goal"], ex["sol1"], ex["sol2"], chat_template=False)
    return prompt, gold


def get_train_dataloader(tokenizer, config):
    train_dataset = load_dataset("ybisk/piqa")["train"]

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


_SOLUTION_RE = re.compile(r"\b(solution\s*[12])\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b([12])\b")


def _normalize_solution(text):
    """Normalize model output to Solution 1 or Solution 2."""
    if text is None:
        return None
    t = text.strip().lower()

    m = _SOLUTION_RE.search(t)
    if m:
        solution_text = m.group(1).lower()
        if "1" in solution_text:
            return "Solution 1"
        elif "2" in solution_text:
            return "Solution 2"

    m2 = _NUMBER_RE.search(t)
    if m2:
        return "Solution 1" if m2.group(1) == "1" else "Solution 2"

    return None


@torch.no_grad()
def compute_piqa_accuracy(
    model,
    tokenizer,
    batch_size=32,
    max_new_tokens=10,
    use_logprob: bool = True,
):
    dataset = load_dataset("ybisk/piqa")["validation"]

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    use_chat_template = hasattr(tokenizer, "apply_chat_template")

    prompts = []
    golds = []

    for ex in dataset:
        gold = piqa_label_text(ex["label"])

        if use_chat_template:
            messages = piqa_prompt(
                ex["goal"], ex["sol1"], ex["sol2"], chat_template=True
            )
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            if "prompt" in ex:
                prompt = ex["prompt"]
            else:
                prompt = piqa_prompt(
                    ex["goal"], ex["sol1"], ex["sol2"], chat_template=False
                )

        prompts.append(prompt)
        golds.append(gold)

    correct = 0
    evaluated = 0

    for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating PIQA"):
        batch_prompts = prompts[i : i + batch_size]
        batch_golds = golds[i : i + batch_size]

        if use_logprob:
            for prompt, gold in zip(batch_prompts, batch_golds):
                choices = [
                    format_label_for_prompt(prompt, "Solution 1"),
                    format_label_for_prompt(prompt, "Solution 2"),
                ]
                pred_label, _ = select_best_choice(
                    prompt,
                    choices,
                    model,
                    tokenizer,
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
                pred = _normalize_solution(out_new)
                evaluated += 1
                correct += int(pred == gold)

    acc = correct / evaluated if evaluated > 0 else 0.0
    print("ACC:", acc)
    return float(acc)
