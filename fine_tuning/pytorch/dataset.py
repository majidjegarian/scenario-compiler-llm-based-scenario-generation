"""Instruction dataset for causal-LM fine-tuning: prompt + target in one sequence, loss on the target only."""

from fine_tuning.build_dataset import INSTRUCTION

# Same template as torchtune's alpaca_dataset, so both training paths see the same prompt.
PROMPT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
IGNORE_INDEX = -100


def prompt_for(description, target):
    return PROMPT.format(instruction=INSTRUCTION.format(ext=target), input=description)


def load_splits(path, seed=42):
    """70/15/15 train/validation/test split of a JSON dataset from build_dataset.py."""
    from datasets import load_dataset

    data = load_dataset("json", data_files=str(path))["train"]
    first = data.train_test_split(test_size=0.3, seed=seed)
    rest = first["test"].train_test_split(test_size=0.5, seed=seed)
    return {"train": first["train"], "validation": rest["train"], "test": rest["test"]}


def encode_example(tokenizer, row, max_length):
    """Token ids, attention mask and labels, padded to max_length; prompt and padding are ignored by the loss."""
    prompt = PROMPT.format(instruction=row["instruction"], input=row["input"])
    prompt_ids = tokenizer(prompt)["input_ids"]
    # Keep room for the target when the description is long.
    prompt_ids = prompt_ids[: max_length // 2]
    target_ids = tokenizer(row["output"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + target_ids)[:max_length]
    labels = ([IGNORE_INDEX] * len(prompt_ids) + target_ids)[:max_length]
    padding = max_length - len(input_ids)
    return {
        "input_ids": input_ids + [tokenizer.pad_token_id] * padding,
        "attention_mask": [1] * len(input_ids) + [0] * padding,
        "labels": labels + [IGNORE_INDEX] * padding,
    }


class InstructionDataset:
    """Map-style dataset for DataLoader and DistributedSampler."""

    def __init__(self, rows, tokenizer, max_length=1024):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        encoded = encode_example(self.tokenizer, self.rows[index], self.max_length)
        return {key: torch.tensor(value) for key, value in encoded.items()}
