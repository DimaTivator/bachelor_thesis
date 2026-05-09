import torch
import re

from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import default_data_collator
from fractions import Fraction
from tqdm import tqdm


def format_train_example(prompt_template, example):
    text = prompt_template.format(
        question=example["question"],
        answer=example["answer"],
    )
    return {"text": text}


def format_test_example(prompt_template, example):
    prompt = prompt_template.format(question=example["question"])
    gold = example["answer"]
    return {"prompt": prompt, "gold": gold}


def tokenize_fn(tokenizer, block_size, example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=block_size,
        padding="max_length",
    )


def add_labels(batch):
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = []
    for ids, mask in zip(input_ids, attention_mask):
        labels.append(
            [token if mask_val == 1 else -100 for token, mask_val in zip(ids, mask)]
        )
    batch["labels"] = labels
    return batch


def extract_gsm_num(text):
    # Regex pattern to find the number following '####'
    pattern = r"####\s*(\d+)"
    # Using re.search to find the first match
    match = re.search(pattern, text)
    if match:
        result = match.group(1)
    else:
        print(text)
        result = ""
    try:
        return int(result.replace(",", ""))
    except:
        print(f"'{result}' can't be converted")
        return 0


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass
    try:
        import unicodedata

        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass
    return False


def extract_num(completion):
    candidates = []

    # 1. "The answer is: ..."
    for m in re.finditer(r"The answer is:\s*([^\n]+)", completion):
        candidates.append(m.group(1).strip())

    # 2. "Final answer: ..."
    for m in re.finditer(r"Final answer:\s*([^\n]+)", completion):
        candidates.append(m.group(1).strip())

    # 3. "#### 12345"
    for m in re.finditer(r"####\s*([^\n]+)", completion):
        candidates.append(m.group(1).strip())

    # 4. \boxed{...}
    for m in re.finditer(r"\\boxed\{([^}]*)\}", completion):
        candidates.append(m.group(1).strip())

    # 5. if no markers found, use the old behavior
    if not candidates:
        text = completion.split("The answer is: ")
        if len(text) > 1:
            candidates.append(text[-1].strip())
        else:
            return None

    results = []

    for extract_ans in candidates:
        # Same numeric / fraction / comma logic as before
        match = re.search(r"[\-+]?\d*[\.,/]?\d+", extract_ans)
        if not match:
            continue

        token = match.group()

        if "/" in token:
            denominator = token.split("/")[1]
            numerator = token.split("/")[0]

            if is_number(denominator) and is_number(numerator):
                if denominator == "0":
                    # fallback if nonsense fraction like x/0
                    value = round(float(numerator.replace(",", "")))
                else:
                    frac = Fraction(token.replace(",", ""))
                    num_numerator = frac.numerator
                    num_denominator = frac.denominator
                    value = round(float(num_numerator / num_denominator))
            else:
                continue
        else:
            # guard against inf
            if float(token.replace(",", "")) == float("inf"):
                continue
            value = round(float(token.replace(",", "")))

        results.append(value)

    return results or None


def get_train_dataloader(tokenizer, config):
    prompt_template_train = """You are a helpful math tutor. Solve the problem step by step and provide the final answer.

### Question:
{question}

### Answer:
{answer}"""

    dataset = load_dataset("openai/gsm8k", "main")
    formatted = dataset["train"].map(
        lambda x: format_train_example(prompt_template_train, x)
    )
    tokenized = formatted.map(
        lambda x: tokenize_fn(tokenizer, config["block_size"], x),
        batched=True,
        remove_columns=[c for c in formatted.column_names if c != "text"],
    )

    tokenized = tokenized.map(add_labels, batched=True)

    data_collator = default_data_collator

    tokenized.set_format(type=None)

    per_device_train_batch_size = config["train_batch_size"]

    g = torch.Generator()
    g.manual_seed(config["seed"])

    train_dataloader = DataLoader(
        tokenized,
        batch_size=per_device_train_batch_size,
        shuffle=True,
        generator=g,
        collate_fn=data_collator,
    )

    return train_dataloader


def get_test_accuracy(model, tokenizer, batch_size=32, max_new_tokens=512):
    prompt_template_test = """You are a helpful math tutor. Solve the problem step by step and give the final answer. The final answer must be one number in format "Final answer: [your number]"

### Question:
{question}

### Answer:
"""

    gsm8k = load_dataset("openai/gsm8k", "main")
    test_set = gsm8k["test"]

    formatted_test = test_set.map(
        lambda x: format_test_example(prompt_template_test, x)
    )

    model.eval()
    model.to("cuda")

    correct = 0
    total = 0

    for i in tqdm(
        range(0, len(formatted_test), batch_size), desc="Evaluating (batched)"
    ):
        batch = formatted_test[i : min(len(formatted_test), i + batch_size)]

        prompts = batch["prompt"]
        golds = [extract_gsm_num(ex) for ex in batch["gold"]]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            max_length=768,
            padding=True,
            truncation=True,
        ).to("cuda")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                output_scores=False,
                do_sample=True,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                top_p=0.95,
                temperature=0.8,
            )

        input_len = inputs["input_ids"].shape[1]
        gen_ids = output_ids[:, input_len:]

        preds_text = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        for pred_text, gold in zip(preds_text, golds):
            if gold is None:
                continue

            pred = extract_num(pred_text)
            # print(pred_text)
            # print(pred)
            # print(gold)

            if pred is not None and (
                (isinstance(pred, list) and any([x == gold for x in pred]))
                or pred == gold
            ):
                correct += 1
                # print("CORRECT")
            total += 1

            # print("------------------------------------------------------------\n")

        # break

    acc = correct / total
    print("ACC:", acc)

    return acc
