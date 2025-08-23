from __future__ import annotations

import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import argparse
from datetime import datetime

from omegaconf import OmegaConf
from tqdm import tqdm

from solver_opt import Solver
from mcts import MCTS
from config import BaseConfig
import os
# os.chdir("/home/v-qingczhang/workspace/Super_MARIO")

# def parse_args():
#     args = argparse.ArgumentParser()
#     args.add_argument('--custom_cfg', type=str, default="./mcts_sft.yaml")
#     args.add_argument(
#          "--question-answer-file", 
#         type=str, 
#         default='/home/v-qingczhang/workspace/Prompt-MolOpt/sme_opt_utils/data/iter_all.json',
#         dest='qaf',
#         help="the file includes question / partial solution (optional) / answer (optional)")
#     args = args.parse_args()

#     return args

args = {'custom_cfg': '/home/v-qingczhang/workspace/sme_opt_utils/mymcts/mcts_sft.yaml', 'qaf': '/home/v-qingczhang/containers/v-qingczhang/processed_molgraph/data/single_4_test.json'}
class Args:
    def __init__(self, **entries):
        self.__dict__.update(entries)

args = Args(**args)
if __name__ == '__main__':
    # args = parse_args()

    config = OmegaConf.structured(BaseConfig)
    if args.custom_cfg:
        custom_config = OmegaConf.load(args.custom_cfg)
        config = OmegaConf.merge(config, custom_config)

    config = OmegaConf.create(OmegaConf.to_yaml(config, resolve=True))
    
    print(config)

    llm_version = os.path.basename(config.model_dir.rstrip("/"))

    import json
    data=json.load(open(args.qaf))
    data.sort(key=lambda x: (str(x['properties'])), reverse=False)
    solver = Solver(config=config)

    # init method

    batch_size = 64
    saved_jsonl_file = f"{args.qaf.split('/')[-1].split('.')[0]}.{llm_version}.{datetime.now().strftime('%Y%m%d%H%M%S')}.jsonl" 
    
    agents = [MCTS(config=config, question=d["input"],properties=d['properties']) 
                for d in data]
    data={}
    for i in tqdm(range(0, len(agents), batch_size)):
        # try:
        trees=solver.solve(agents[i:i+batch_size])
        outputs=solver.output(trees)
        data.update(outputs)
        # except:
        #     print(f"Error in solving {i}")
        #     pass
            

    with open(saved_jsonl_file, 'w') as writer:
        json.dump(data, writer, indent=4)
