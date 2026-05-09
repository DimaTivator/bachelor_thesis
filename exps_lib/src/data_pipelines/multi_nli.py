import re
import torch

from .data_common import format_label_for_prompt, select_best_choice

from tqdm import tqdm
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
from torch.utils.data import DataLoader
from datasets import load_dataset


def multi_nli_prompt(premise: str, hypothesis: str) -> str:
    return (
        "Determine the relationship between the premise and the hypothesis.\n"
        "Reply with exactly one of: entailment, neutral, contradiction.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
    )


def multi_nli_label_text(label) -> str:
    if isinstance(label, str):
        t = label.strip().lower()
        if t in {"entailment", "neutral", "contradiction"}:
            return t
        raise ValueError(f"Unexpected label string: {label!r}")

    li = int(label)
    if li == 0:
        return "entailment"
    if li == 1:
        return "neutral"
    if li == 2:
        return "contradiction"
    if li == -1:
        raise ValueError(
            "Unlabeled example (label=-1). Filter these out before training/eval."
        )
    raise ValueError(f"Unexpected label value: {label!r}")


def _example_to_prompt_and_gold(ex):
    if "prompt" in ex:
        prompt = ex["prompt"]
        gold = ex.get("label_text", None)
        if gold is None and "label" in ex and int(ex["label"]) != -1:
            gold = multi_nli_label_text(ex["label"])
        return prompt, multi_nli_label_text(gold)

    prompt = multi_nli_prompt(ex["premise"], ex["hypothesis"])
    gold = multi_nli_label_text(ex["label"])
    return prompt, gold


@dataclass
class MultiNLISFTCollator:
    tokenizer: PreTrainedTokenizerBase
    max_length: int = 1024

    def __post_init__(self):
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, batch):
        input_ids_list = []
        attention_mask_list = []
        labels_list = []

        for ex in batch:
            prompt, gold = _example_to_prompt_and_gold(ex)

            prompt_enc = self.tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )
            label_text = format_label_for_prompt(prompt, gold)
            full_text = prompt + label_text
            full_enc = self.tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )

            input_ids = torch.tensor(full_enc["input_ids"], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

            labels = input_ids.clone()
            prompt_len = len(prompt_enc["input_ids"])
            labels[:prompt_len] = -100  # mask prompt tokens

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            labels_list.append(labels)

        input_ids_padded = torch.nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        attention_mask_padded = torch.nn.utils.rnn.pad_sequence(
            attention_mask_list, batch_first=True, padding_value=0
        )
        labels_padded = torch.nn.utils.rnn.pad_sequence(
            labels_list, batch_first=True, padding_value=-100
        )

        return {
            "input_ids": input_ids_padded,
            "attention_mask": attention_mask_padded,
            "labels": labels_padded,
        }


def get_train_dataloader(tokenizer, config):
    ds = load_dataset("nyu-mll/multi_nli")["train"]
    ds = ds.filter(lambda ex: int(ex["label"]) != -1)

    collator = MultiNLISFTCollator(
        tokenizer=tokenizer,
        max_length=int(config.get("max_length", 1024)),
    )

    g = torch.Generator()
    g.manual_seed(int(config["seed"]))

    return DataLoader(
        ds,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=g,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


_CONTR_RE = re.compile(r"\bcontradiction\b", re.IGNORECASE)
_NEUTRAL_RE = re.compile(r"\bneutral\b", re.IGNORECASE)
_ENT_RE = re.compile(r"\bentailment\b", re.IGNORECASE)
_DIGIT_RE = re.compile(r"\b([012])\b")


def _normalize_multi_nli_output(text: str):
    if not text:
        return None
    t = text.strip()

    if _CONTR_RE.search(t):
        return "contradiction"
    if _NEUTRAL_RE.search(t):
        return "neutral"
    if _ENT_RE.search(t):
        return "entailment"

    m = _DIGIT_RE.search(t)
    if m:
        d = int(m.group(1))
        return {0: "entailment", 1: "neutral", 2: "contradiction"}[d]

    return None


@torch.no_grad()
def compute_multi_nli_accuracy(
    model,
    tokenizer,
    batch_size: int = 32,
    split: str = "validation_matched",
    max_length: int = 1024,
    max_new_tokens: int = 6,
    use_logprob: bool = True,
):
    ds = load_dataset("nyu-mll/multi_nli")[split]
    ds = ds.filter(lambda ex: int(ex["label"]) != -1)

    device = next(model.parameters()).device
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_logprob = use_logprob and not getattr(model.config, "is_encoder_decoder", False)

    prompts, golds = [], []
    for ex in ds:
        prompt, gold = _example_to_prompt_and_gold(ex)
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
                    format_label_for_prompt(prompt, "entailment"),
                    format_label_for_prompt(prompt, "neutral"),
                    format_label_for_prompt(prompt, "contradiction"),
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

            for new_text, gold in zip(decoded, batch_golds):
                pred = _normalize_multi_nli_output(new_text)
                evaluated += 1
                correct += int(pred == gold)

    acc = float(correct / evaluated) if evaluated else 0.0
    print("ACC:", acc)
    return acc


@torch.no_grad()
def compute_multi_nli_accuracy_both(
    model,
    tokenizer,
    batch_size: int = 32,
    max_length: int = 1024,
    max_new_tokens: int = 6,
):
    acc_matched = compute_multi_nli_accuracy(
        model,
        tokenizer,
        split="validation_matched",
        batch_size=batch_size,
        max_length=max_length,
        max_new_tokens=max_new_tokens,
    )
    acc_mismatched = compute_multi_nli_accuracy(
        model,
        tokenizer,
        split="validation_mismatched",
        batch_size=batch_size,
        max_length=max_length,
        max_new_tokens=max_new_tokens,
    )
    return (float(acc_matched) + float(acc_mismatched)) / 2
