from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import os
os.environ["HF_ENDPOINT"] = 'https://hf-mirror.com'
from dataclasses import dataclass, field
from transformers import Trainer, AutoModelForCausalLM
import datasets
import json
import torch
import transformers
import pandas as pd
import wandb
# from tokenizer import NlmLlama3Tokenizer
import random


# Training - prepare
@dataclass
class ModelArguments:
    model_path: Optional[str]=field(default="")
    padding_side: Optional[str]=field(default='right')
    tokenizer_path: Optional[str]=field(default="")

@dataclass
class DataArguments:
    data_path: str = field(default="", metadata={"help": "Path to the training data."})
    template_variation: bool = field(default=True, metadata={"help": "whether to use template variation"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=4096,metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."})
    flash_attn: bool = field(default=True)
    output_dir: str = field(default="", metadata={"help": "The output directory where the model predictions and checkpoints will be written."})
    per_device_train_batch_size: int = 4
    remove_unused_columns: bool=False

@dataclass
class WandbArguments:
    wandb_project: str = field(default="MolOpt-Project")
    wandb_name: Optional[str] = field(default=None)
    # 添加这个字段
    wandb_offline: bool = field(
        default=False, 
        metadata={"help": "Whether to run wandb in offline mode."}
    )

parser = transformers.HfArgumentParser((ModelArguments, DataArguments,WandbArguments, TrainingArguments))
model_args, data_args, wandb_args,training_args = parser.parse_args_into_dataclasses()
# tokenizer= NlmLlama3Tokenizer.from_pretrained(model_args.tokenizer_path)
tokenizer = transformers.AutoTokenizer.from_pretrained(model_args.tokenizer_path)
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
    # only_result=random.random()>0
    # template = 'Instruction: {q}\n\n\nResponse: {a}'
    # if only_result:
        # length = len(tokenizer(template.format(q=example['input'],a=example['output'].split('Result:')[-1]),add_special_tokens=False)['input_ids'])
    # else:
    q=example['instruction'].replace('[START_I_SMILES]','"').replace('[END_I_SMILES]','"')
    i=example['input'].replace('[START_I_SMILES]','"').replace('[END_I_SMILES]','"')
    a=example['output'].replace('[START_I_SMILES]','"').replace('[END_I_SMILES]','"')
    PROMPT="You are a chemist, you should think like a human expert and answer the question"
    instruction = tokenizer(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(PROMPT,q+'\n'+i) ,
            add_special_tokens=False,
        )
    response = tokenizer(f"{a}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.eos_token_id]
    attention_mask = (
        instruction["attention_mask"] + response["attention_mask"] + [1]
    )
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.eos_token_id]

    
    # length = len(tokenizer(template.format(q=q,a=''),add_special_tokens=False)['input_ids'])
    # tokenized = tokenizer(template.format(q=q,a=a),add_special_tokens=True)['input_ids']
    # input_ids = torch.tensor(tokenized, dtype=torch.long)
    # labels = input_ids.clone()
    # labels[:length] = -100
    # attention_mask = torch.ones(input_ids.shape[-1], dtype=torch.long)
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

model = AutoModelForCausalLM.from_pretrained(model_args.model_path)

from torch.nn import CrossEntropyLoss
# class WeightedLossTrainer(Trainer):
#     def compute_loss(self, model, inputs, return_outputs=False):
#         labels = inputs.get("labels")
#         outputs = model(**inputs)
#         logits = outputs.get("logits")
#         loss_fn = CrossEntropyLoss()

#         loss = loss_fn(logits, labels)
#         return (loss, outputs) if return_outputs else loss

trainer = Trainer(
                model=model, 
                args=training_args,
                train_dataset=dataset,
                data_collator=DataCollator(tokenizer,None),
                tokenizer=tokenizer
                )

trainer.train()
# trainer.save_state()
trainer.save_model(output_dir=training_args.output_dir)