"""
author: lmp-decaderan
email: ldecaderan@gmail.com
"""
from __future__ import annotations

import os
import copy
# os.environ["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
import random
import torch
import numpy as np
import tools
from functools import partial
from typing import Optional, Any, Dict, List, Callable, Type, Tuple
from tqdm import tqdm
from abc import abstractmethod
from omegaconf import DictConfig, OmegaConf
import sys
from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput
from tokenizer import NlmLlama3Tokenizer
from mcts import MCTS
# from ..mcts_math.llms.local_llms import local_generator, server_generator
# from ..mcts_math.llms.local_llm_engine import llm_engine
# from ..mcts_math.constants import TIMEOUT_SECONDS, ERROR_COLOR


def set_seed(seed: int = 1024) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # logger.info(f"Random seed set as {seed}")

def bad_word_processor(token_ids, logits):
    # remove <unk>
    logits[128257] = float("-inf")
    return logits

def clip(num, min_value, max_value):
    return max(min(num, max_value), min_value)

class Solver():
    def __init__(
            self,
            config: Any,
            stop: List[str] = None,
            llm: Optional[Callable[[Any], List[str]]] = None,
            llm_model_id: Optional[str] = None ,
            engine: Optional[LLM] = None,
            generate_sampling_params: Optional[SamplingParams] = None,
            value_sampling_params: Optional[SamplingParams] = None,
            max_solver_steps: int = 1):
        self.tokenizer= NlmLlama3Tokenizer.from_pretrained(config.tokenizer_dir)
        self.config = config
        self.stop = stop
        self.llm = llm
        self.llm_model_id = llm_model_id
        self.engine = engine
        self.generate_sampling_params = generate_sampling_params
        self.value_sampling_params = value_sampling_params
        self.max_solver_steps = max_solver_steps

        self.llm_model_id = self.config.model_dir

        if self.config.stop:
            # omegaconf.listconfig.ListConfig -> list
            self.stop = OmegaConf.to_object(self.config.stop)

        self.llm = self.create_llm()
        self.max_solver_steps = self.config.iterations
        self.config.step_beam_width = 1

    def generate(self, sampling_params: SamplingParams,input_ids=None,text=None) -> List[RequestOutput]:
        if input_ids is None:
            input_ids=[self.tokenizer(t, max_length=2048)['input_ids'] for t in text]
        # print(text)
        # print(input_ids)
        outputs=[]
        # for i in range(len(input_ids)):
        #     try:
        #         outputs.extend(llm.generate(prompt_token_ids=[input_ids[i]], sampling_params=sampling_params))
        #     except:
        #         print((f"Error in generating output for {text[i]}"))
        #         raise Exception
        outputs = self.engine.generate(prompt_token_ids=input_ids, sampling_params=sampling_params)
        for output in outputs:
            for o in output.outputs:
                o.text=self.tokenizer.decode(o.token_ids).replace('<m>','')
        return outputs
            
    def create_llm(self) -> Callable[[...], List[str]]: # type: ignore
        if self.config.seed:
            set_seed(self.config.seed)
        self.engine= LLM(
            model=self.config.model_dir, 
            tensor_parallel_size=1, 
            trust_remote_code=True,
            skip_tokenizer_init=True,
            seed=self.config.seed,
            swap_space=self.config.swap_space,
            gpu_memory_utilization=0.1
        )

        self.generate_sampling_params = SamplingParams(
            stop_token_ids =self.stop,
            include_stop_str_in_output =True,
            max_tokens = self.config.max_tokens,
            logits_processors=[bad_word_processor]
        )
        return lambda input_ids, sampling_params: self.generate(sampling_params,input_ids=input_ids)

    # just generate prompt for current nodes
    def generate_preprocess(self, trees: List[MCTS]) -> Tuple[List[str], List[int], List[MCTS], List[MCTS]]:
        prompts = []
        prompts_span = [0]
        valid_trees = [] 
        invalid_trees = []

        for tree in trees:
            if tree.should_generate_next():
                tree_prompts = tree.create_prompt()
                prompts.extend(tree_prompts)
                prompts_span.append(prompts_span[-1] + len(tree_prompts))
                valid_trees.append(tree)
            else:
                invalid_trees.append(tree)
        return prompts, prompts_span, valid_trees, invalid_trees
    def generate_preprocess_ids(self, trees: List[MCTS]) -> Tuple[List[str], List[int], List[MCTS], List[MCTS]]:
        ids = []
        ids_span = [0]
        valid_trees = [] 
        invalid_trees = []

        for tree in trees:
            if tree.should_generate_next():
                tree_ids = tree.create_prompt_from_ids()
                ids.extend(tree_ids)
                ids_span.append(ids_span[-1] + len(tree_ids))
                valid_trees.append(tree)
            else:
                invalid_trees.append(tree)
        return ids, ids_span, valid_trees, invalid_trees
    # def postprocess(
    #     self, 
    #     valid_trees: List[MCTS], 
    #     invalid_trees: List[MCTS],
    # ) -> List[MCTS]:

    #     # update solvers
    #     invalid_trees.extend(valid_trees)
    #     return invalid_trees
    
            
    def solve(self, trees: List[MCTS]):
        for tree in trees:
            tree.root.state['token_ids'] = self.tokenizer.encode(tree.root.state["text"])
        for step in tqdm(range(self.max_solver_steps), desc="Step Processing"):

            ids, ids_span, valid_trees, invalid_trees = self.generate_preprocess_ids(trees)
            
            if len(valid_trees) < 1:
                break
            
            n = self.config.n_generate_sample
            self.generate_sampling_params.n = n
            self.generate_sampling_params.best_of = n

            outputs = self.llm(ids, self.generate_sampling_params)
            # post-process outputs
            reconstructed_outputs = [outputs[bos_idx : eos_idx] for bos_idx, eos_idx in zip(ids_span, ids_span[1:])]

            for tree,outputs in zip(valid_trees,reconstructed_outputs):
                tree.generate_next_step(outputs)

            # compute value
            smiles=[]
            properties_smiles={}
            for tree in valid_trees:
                for node in tree.wait_for_reward_nodes:
                    for prop in tree.properties.keys():
                        if prop not in properties_smiles.keys():
                            properties_smiles[prop]=[]
                        # record the index of the smiles for each property
                        properties_smiles[prop].append(node.smiles)

            properties={}
            for k in properties_smiles.keys():
                result_k=tools.compute_property(properties_smiles[k],k)
                for s in properties_smiles[k]:
                    if s not in properties.keys():
                        properties[s]={}
                    properties[s][k]=result_k.pop(0)

            for tree in valid_trees:
                for node in tree.wait_for_reward_nodes:
                    for k in tree.properties.keys():
                        node.state[k]=properties[node.smiles][k]
                    node.state['similarity']=tools.similarity(node.smiles,tree.root.smiles)
                    reward = 0
                    sucess=True
                    for k in tree.properties.keys():
                        ppt_reward=clip((node.state[k] - tree.root.state[k])/tree.properties[k],-2,1.5)
                        if ppt_reward<0:
                            sucess=False
                        reward += ppt_reward
                        reward+=(node.state['similarity']-0.6)/0.4
                        if (node.state['similarity']-0.6)<0:
                            sucess=False
                        # only non-root node has to add text change
                        if node.parent:
                            node.state["text"] += ": %.2f"%node.state[k] + '\nStep:'
                            node.state["token_ids"] += self.tokenizer.encode(": %.2f"%node.state[k] + '\nStep:',add_special_tokens=False)
                    
                    reward /= len(tree.properties.keys())

                    node.state['sucess'] = sucess
                    if sucess:
                        t_node=node.parent
                        while t_node is not None:
                            t_node.state['have_sucess_child']=True
                            t_node=t_node.parent
                    # print(node.state["text"])

                    node.update_recursive(reward,tree.root)
                tree.wait_for_reward_nodes=[]
            
            for tree in valid_trees:
                if tree is not None:
                    tree.select_next_step()

        return trees
    

    
    def output(self, trees: List[MCTS]):
        jsonlines = {}
        for i, solver in enumerate(trees):         
            jsonlines[solver.question] = solver.return_states()
        return jsonlines
