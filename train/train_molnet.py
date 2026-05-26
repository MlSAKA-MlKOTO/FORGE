"""
Train on MoleculeNet datasets. Supports merging multiple train files.

Usage:
    # Single dataset
    python train_molnet.py \
        --model_path /path/to/base_model \
        --train_files molnet_bbbp_train_frag.json \
        --output_dir output/molnet_bbbp

    # Multiple datasets merged
    python train_molnet.py \
        --model_path /path/to/base_model \
        --train_files "molnet_bbbp_train_frag.json,molnet_hiv_train_frag.json" \
        --output_dir output/molnet_bbbp_hiv

    # With Stage 1.5 ChEMBL data
    python train_molnet.py \
        --model_path /path/to/base_model \
        --train_files "stage15_chembl_pred_train.json,molnet_bbbp_train_frag.json" \
        --output_dir output/chembl_bbbp
"""
import os
os.environ["HF_ENDPOINT"] = 'https://hf-mirror.com'
from dataclasses import dataclass, field
from typing import Optional
import json
import random

import torch
import transformers
from transformers import Trainer, AutoModelForCausalLM
import datasets
import pandas as pd
import wandb

from qwen3_mol_tokenizer import Qwen3MolTokenizer


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

@dataclass
class ModelArguments:
    model_path: str = field(metadata={"help": "Path to pretrained model"})
    tokenizer_path: Optional[str] = field(default=None, metadata={"help": "Tokenizer path (default: same as model_path)"})
    use_flash_attn: bool = field(default=True)
    use_torch_compile: bool = field(default=False)


@dataclass
class DataArguments:
    train_files: str = field(metadata={"help": "Comma-separated train JSON files (relative to data_dir)"})
    data_dir: str = field(default="/data/qingczhang/molecule/SME/sme_data/property_prediction")
    max_length: int = field(default=3072)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    output_dir: str = field(default="output/molnet")
    per_device_train_batch_size: int = field(default=4)
    gradient_accumulation_steps: int = field(default=4)
    num_train_epochs: int = field(default=3)
    learning_rate: float = field(default=2e-5)
    warmup_ratio: float = field(default=0.1)
    logging_steps: int = field(default=50)
    save_strategy: str = field(default="epoch")
    remove_unused_columns: bool = field(default=False)
    optim: str = field(default="adamw_torch")
    bf16: bool = field(default=True)


@dataclass
class WandbArguments:
    wandb_project: str = field(default="MoleculeNet")
    wandb_name: Optional[str] = field(default=None)
    wandb_offline: bool = field(default=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_train_data(train_files: str, data_dir: str):
    """Load and merge multiple train JSON files."""
    paths = [os.path.join(data_dir, f.strip()) for f in train_files.split(',')]

    all_data = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
            all_data.extend(data)
            print(f"  Loaded {len(data)} samples from {os.path.basename(path)}")

    random.shuffle(all_data)
    print(f"  Total: {len(all_data)} train samples")

    df = pd.json_normalize(all_data)
    return datasets.Dataset.from_pandas(df)


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a chemist, you should think like a human expert and answer the question"


def tokenize_function(example, tokenizer, max_length):
    q = example['instruction']
    i = example['input']
    a = example['output']

    instruction = tokenizer(
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{q}\n{i}<|im_end|>\n"
        f"<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    response = tokenizer(a, add_special_tokens=False)

    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.eos_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.eos_token_id]

    input_ids = torch.tensor(input_ids, dtype=torch.long)[:max_length]
    attention_mask = torch.tensor(attention_mask, dtype=torch.long)[:max_length]
    labels = torch.tensor(labels, dtype=torch.long)[:max_length]

    return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def pad_batch(batch):
    max_length = max(len(x['input_ids']) for x in batch)
    input_ids = torch.stack([
        torch.cat([x['input_ids'], torch.zeros(max_length - len(x['input_ids']), dtype=torch.long)])
        for x in batch
    ])
    labels = torch.stack([
        torch.cat([x['labels'], -100 * torch.ones(max_length - len(x['labels']), dtype=torch.long)])
        for x in batch
    ])
    attention_mask = torch.stack([
        torch.cat([x['attention_mask'], torch.zeros(max_length - len(x['attention_mask']), dtype=torch.long)])
        for x in batch
    ])
    return dict(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


class DataCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        batch = [tokenize_function(f, self.tokenizer, self.max_length) for f in features]
        return pad_batch(batch)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, WandbArguments, TrainingArguments))
    model_args, data_args, wandb_args, training_args = parser.parse_args_into_dataclasses()

    tokenizer_path = model_args.tokenizer_path or model_args.model_path
    tokenizer = Qwen3MolTokenizer.from_pretrained(tokenizer_path)

    wandb.init(
        project=wandb_args.wandb_project,
        id=wandb_args.wandb_name,
        name=wandb_args.wandb_name,
        mode="offline" if wandb_args.wandb_offline else "online",
        settings=wandb.Settings(init_timeout=120),
    )
    wandb.config.update(training_args)
    wandb.config.update(model_args)
    wandb.config.update(data_args)

    train_dataset = load_train_data(data_args.train_files, data_args.data_dir)

    model_kwargs = {}
    if model_args.use_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_args.model_path, **model_kwargs)

    if model_args.use_torch_compile:
        model = torch.compile(model)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollator(tokenizer, data_args.max_length),
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(output_dir=training_args.output_dir)
    print(f"Model saved to {training_args.output_dir}")


if __name__ == '__main__':
    main()
