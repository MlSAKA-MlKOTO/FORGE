from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import os
os.environ["HF_ENDPOINT"] = 'https://hf-mirror.com'
from dataclasses import dataclass, field
from transformers import Trainer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
import datasets
import json
import torch
import transformers
import pandas as pd
import wandb
import random


# Training - prepare
@dataclass
class ModelArguments:
    model_path: Optional[str]=field(default="/home/user/workspace/mol1b")
    padding_side: Optional[str]=field(default='right')
    tokenizer_path: Optional[str]=field(default="/home/user/workspace/mol1b")
    use_flash_attn: bool = field(default=True, metadata={"help": "Use Flash Attention 2"})
    use_torch_compile: bool = field(default=False, metadata={"help": "Apply torch.compile to the model"})

@dataclass
class DataArguments:
    data_path: str = field(default="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/data/step1_train.json", metadata={"help": "Path to the training data."})
    template_variation: bool = field(default=True, metadata={"help": "whether to use template variation"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=4096,metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."})
    output_dir: str = field(default="/home/user/workspace/Prompt-MolOpt/sme_opt_utils/output", metadata={"help": "The output directory where the model predictions and checkpoints will be written."})
    per_device_train_batch_size: int = 4
    remove_unused_columns: bool=False

@dataclass
class WandbArguments:
    wandb_project: str = field(default="MolOpt-Project")
    wandb_name: Optional[str] = field(default=None)
    wandb_offline: bool = field(
        default=True,
        metadata={"help": "Whether to run wandb in offline mode."}
    )

parser = transformers.HfArgumentParser((ModelArguments, DataArguments, WandbArguments, TrainingArguments))
model_args, data_args, wandb_args, training_args = parser.parse_args_into_dataclasses()
# tokenizer = transformers.AutoTokenizer.from_pretrained(model_args.tokenizer_path)
from molxpt_tokenizer import MolxptTokenizer
tokenizer=MolxptTokenizer('/data/qingczhang/molecule/SME/models/molxpt/vocab.json','/data/qingczhang/molecule/SME/models/molxpt/merges.txt')
wandb.init(
    project=wandb_args.wandb_project,
    id=f"{wandb_args.wandb_name}",
    name=wandb_args.wandb_name,
    mode="offline" if wandb_args.wandb_offline else "online",
    settings=wandb.Settings(init_timeout=120),
)
wandb.config.update(training_args)
wandb.config.update(model_args)
wandb.config.update(data_args)

def pad_batch(batch):
    max_length = max([len(x['input_ids']) for x in batch])
    input_ids = torch.stack([torch.cat([x['input_ids'],torch.zeros(max_length-len(x['input_ids']),dtype=torch.long)]) for x in batch])
    labels = torch.stack([torch.cat([x['labels'],-100*torch.ones(max_length-len(x['labels']),dtype=torch.long)]) for x in batch])
    attention_mask = torch.stack([torch.cat([x['attention_mask'],torch.zeros(max_length-len(x['attention_mask']),dtype=torch.long)]) for x in batch])
    return dict(input_ids=input_ids,attention_mask=attention_mask,labels=labels)

def tokenize_function(example,train=True):
    q=example['instruction'].replace('<start_smiles>','<start-of-mol>').replace('<end_smiles>','<end-of-mol>')
    i=example['input'].replace('<start_smiles>','<start-of-mol>').replace('<end_smiles>','<end-of-mol>')
    a=example['output'].replace('<start_smiles>','<start-of-mol>').replace('<end_smiles>','<end-of-mol>')
    instruction = tokenizer(
            "### Instruction{}\n### Input\n{}\n### Output\n".format(q,i) ,
            add_special_tokens=False,
        )
    response = tokenizer(a, add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.eos_token_id]
    attention_mask = (
        instruction["attention_mask"] + response["attention_mask"] + [1]
    )
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.eos_token_id]

    input_ids=torch.tensor(input_ids, dtype=torch.long)[:1024]
    attention_mask=torch.tensor(attention_mask, dtype=torch.long)[:1024]
    labels=torch.tensor(labels, dtype=torch.long)[:1024]
    return dict(input_ids=input_ids,attention_mask=attention_mask,labels=labels)

class DataCollator:
    """Simple data collator for language modeling with padding."""
    def __init__(self, tokenizer, additional_args):
        self.tokenizer = tokenizer
        self.additional_args = additional_args
        self.pad_token_id = self.tokenizer.bos_token_id

    def __call__(self, features: Any) -> Dict[str, Any]:
        batch=[tokenize_function(feature) for feature in features]
        return pad_batch(batch)

transformers.logging.set_verbosity_info()
file=json.load(open(data_args.data_path))
df = pd.json_normalize(file)
dataset = datasets.Dataset.from_pandas(df)

# Load model with Flash Attention 2 if requested
model_kwargs = {}
# if model_args.use_flash_attn:
#     model_kwargs["attn_implementation"] = "flash_attention_2"
#     model_kwargs["torch_dtype"] = torch.bfloat16

model = AutoModelForCausalLM.from_pretrained(model_args.model_path, **model_kwargs)

# Apply torch.compile for faster training
if model_args.use_torch_compile:
    model = torch.compile(model)

trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=dataset,
                data_collator=DataCollator(tokenizer,None),
                tokenizer=tokenizer
                )

trainer.train()
trainer.save_model(output_dir=training_args.output_dir)