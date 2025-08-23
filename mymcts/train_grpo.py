import torch
torch.manual_seed(42)
import json
from mygrpo import GRPOConfig, GRPOTrainer
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import sys
sys.path.append('/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/mymcts')
import json
import argparse
from datetime import datetime
from omegaconf import OmegaConf
from tqdm import tqdm
from solver_opt import Solver
from mcts import MCTS
from config import BaseConfig
import warnings
warnings.filterwarnings("ignore")

import logging
import sys
logging.getLogger("vllm").setLevel(logging.ERROR) 

dataset = json.load(open("/home/v-qingczhang/workspace/sme_opt_utils/data/iter_all.json"))

args = {'custom_cfg': '/home/v-qingczhang/workspace/sme_opt_utils/mymcts/mcts_sft.yaml', 'qaf': '/home/v-qingczhang/workspace/sme_opt_utils/data/iter_all.json'}
class Args:
    def __init__(self, **entries):
        self.__dict__.update(entries)

args = Args(**args)

config = OmegaConf.structured(BaseConfig)
if args.custom_cfg:
    custom_config = OmegaConf.load(args.custom_cfg)
    config = OmegaConf.merge(config, custom_config)

config = OmegaConf.create(OmegaConf.to_yaml(config, resolve=True))

training_args = GRPOConfig(output_dir="SFM1B-GRPO",per_device_train_batch_size=4,num_generations=2,save_steps=100,bf16=True)
trainer = GRPOTrainer(
    model="/home/v-qingczhang/containers/v-qingczhang/model/train_all_multi_turn_no_frag",
    args=training_args,
    train_dataset=dataset,
    mcts_config=config
)
trainer.train()
