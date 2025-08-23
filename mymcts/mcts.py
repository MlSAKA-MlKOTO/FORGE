"""
author: lmp-decaderan
email: ldecaderan@gmail.com

reviewed: lovecambi
email: interfk@gmail.com
"""
from __future__ import annotations
from rdkit import Chem
import os
import random
import torch
import numpy as np
import regex as re
from typing import Dict, Any, Optional, Type, List, Tuple, Callable, Union
import logging
from vllm.outputs import CompletionOutput, RequestOutput
from config import BaseConfig
from mcts_node import MCTSNode
from constants import (
    TOO_MANY_STEPS,
    INVALID_SMILES,
    NO_VALID_CHILD
)
TEMPLATE = 'Instruction: {q}\n\n\nResponse:{a}'
logging.basicConfig(level=logging.INFO)

def find_last_smiles(text: str):
    """
    Find SMILES string in the text.
    """

    smis=re.findall(r'<mol>(.*?)</mol>',text)
    return smis[-1] if smis else None

class MCTS():
    def __init__(self,config:BaseConfig,question:str,properties:Dict[str,float]):
        self.config = config
        self.question = question
        self.properties=properties
        root = MCTSNode(
            parent=None, 
            c_puct=self.config.c_puct,
        )

        root.tag = "0"
        root.depth = 0
        root.state["text"] = TEMPLATE.format(q=self.question,a='')
        # root.state['token_ids'] = tokenizer.encode(TEMPLATE.format(self.question,''))
        root.smiles=find_last_smiles(self.question)
        # TODO: add other original_properties
        
        self.root = root
        self.wait_for_reward_nodes = [self.root]
        self.all_valid_nodes = [self.root]
        self.current_node = self.root

    # completed, select the best child of a tree according to the puct
    def selection(self) -> Optional[Type[MCTSNode]]:
        node = self.root
        
        while node.has_children() or node.is_terminal:
            
            next_node = self.select_child(node)     # To encourage exploration, select from non-terminal children
            if next_node is None:                   # if None，it mean all children are terminal
                node.is_terminal = True
                break
            node = next_node
    
        return None if node.is_terminal else node

    # completed, select the best child of a node according to the puct
    def select_child(self, node: Type[MCTSNode]) -> Optional[Type[MCTSNode]]:
        # TODO: implement multi-strategy
        # select the best child according to the puct
        best_value = -float("inf")
        best_childs = []
        for child in node.children:
            if child.is_terminal:
                continue
            puct_value = child.puct()
            if puct_value == best_value:
                best_childs.append(child)
            elif puct_value > best_value:
                best_value = puct_value
                best_childs = [child]

        return random.choice(best_childs) if best_childs else None

    # completed, expand a node with the outputs from vllm
    def expand_node(self, outputs: List[CompletionOutput], node: Type[MCTSNode]) -> None:
        # if self.config.remove_duplicate:
        dedup_outputs = []
        dedup_keys = set()
        for output in outputs[0].outputs:
            key = output.text.strip()
            if not key in dedup_keys:
                dedup_keys.add(key)
                dedup_outputs.append(output)
        outputs = dedup_outputs
        for idx, output in enumerate(outputs):
            prior_prob = np.exp(output.cumulative_logprob / len(output.token_ids))
            self.create_child(output, node, prior_prob, idx)

    # uncompleted, create a child node, also update their value
    # TODO: add other properties
    def create_child(
        self, 
        output,
        node: Type[MCTSNode],
        prior_prob: float,
        idx: int,

    ) -> None:
        step_result = output.text
        # ouput_token_ids = output.token_ids
        
        new_node = MCTSNode(
            parent=node, 
            c_puct=self.config.c_puct,
        )

        new_node.tag = f"{node.tag}.{idx}"
        new_node.state["token_ids"]=output.token_ids
        new_node.depth = node.depth + 1
        new_node.prior = prior_prob
        # new_node.state['token_ids'] = token_ids
        new_node.smiles = find_last_smiles(step_result)
        if '<|eot_id|>' in step_result:
            new_node.is_terminal = True
            new_node.state["text"] = step_result
            new_node.state["final_answer"] = step_result
        elif new_node.smiles is None or Chem.MolFromSmiles(new_node.smiles) is None or step_result.count('<mol>')!=step_result.count('</mol>'):
            new_node.is_terminal = True
            new_node.state["text"] = step_result
            new_node.state["final_answer"] = INVALID_SMILES
            self.eval_final_answer(new_node)
        else:
            # wait to compute value
            new_node.state["text"] = step_result
            self.wait_for_reward_nodes.append(new_node)

        if not new_node.is_terminal and new_node.depth > self.config.max_depth:
            new_node.is_terminal = True
            new_node.state["final_answer"] = TOO_MANY_STEPS
            self.eval_final_answer(new_node)

        node.children.append(new_node)
        self.all_valid_nodes.append(new_node)

    def is_correct(self, node: Type[MCTSNode]) -> bool:
        correct=True
        for k,v in self.properties.items():
            if v>0 and node.state[k]<self.root.state[k]+v:
                correct=False
                break
            if v<0 and node.state[k]>self.root.state[k]+v:
                correct=False
                break
        return correct
            
        
    # uncompleted, eval a terminal node
    # TODO: add a more complex result eval function 
    def eval_final_answer(self, node: Type[MCTSNode]) -> None:
        if node.state["final_answer"] in [NO_VALID_CHILD, TOO_MANY_STEPS, INVALID_SMILES]:
            node.update_recursive(self.config.negative_reward, self.root)
            return 
        
  
        node.update_recursive(self.config.positive_reward if self.is_correct(node) else self.config.negative_reward, self.root)
        
    # completed, set next step as current node for the tree
    def select_next_step(self) -> None:
        """process output from vllm
        e.g.,
        prompts = tree.create_prompt(is_value_only=True)
        outputs = llm.generate(prompts, sampling_params)
        for output in outputs:
            step_generate(output)
        """

        selection_node = self.selection()
        if selection_node is not None:
            self.current_node = selection_node
        else:
            logging.warning("No valid child, remain the node.")
    
    # completed, generate child nodes for the tree
    def generate_next_step(self, outputs: List[RequestOutput]) -> None:
        """process output from vllm
        e.g.,

        outputs = llm.generate(prompts, sampling_params)
        for output in outputs:
            step_generate(output)
        """
        self.expand_node(outputs, self.current_node)

    def return_states(self) -> Dict[str, Union[Any, Dict[str, str]]]:
        candidates = [self.root]
        states = {}
        while candidates:
            node = candidates.pop(0)
            
            states[node.tag] = node.state
            states[node.tag]["reward"] = node.reward
            states[node.tag]["q_value"] = node.q_value()
            states[node.tag]["prior"] = node.prior
            states[node.tag]["visit_count"] = node.visit_count()
            try:
                del states[node.tag]['token_ids']
            except:
                pass
            if node.has_children():
                candidates.extend(node.children)
        return states
    
    def should_generate_next(self) -> bool:
        need_generate = False
        if not self.current_node.is_terminal:
            need_generate = True
        return need_generate
    
    def collect_partial_solution(self, node: Type[MCTSNode]) -> str:
        partial_solution = []
        while node.parent is not None:
            partial_solution.append(node.state["text"])
            node = node.parent

        return "".join(partial_solution[::-1])

    def create_prompt(
        self,
        multi_turn: bool = True,
    ) -> str:
        """
        if is_value_only, the prompt is used to produce value estimate.
        """
        if self.current_node.is_terminal:
            return []
        template = 'Instruction: {q}\n\n\nResponse:{a}'
        prompt=''
        
        if multi_turn or self.current_node.parent is None:
            partial_solution = self.collect_partial_solution(self.current_node)
            prompt = template.format(q=self.question, a=partial_solution)
            # print(prompt)
        else:
            # try:
            q=re.sub(r"<mol>.*?</mol>", "<mol>{smiles}</mol>", self.question)
            q.format(smiles=self.current_node.parent.smiles)
            prompt = template.format(q=q, a='')
            # except:
            #     logging.warning("Error in create_prompt")
            #     logging.info(self.current_node.parent.smiles)
            #     logging.info(self.question)
            #     prompt = template.format(q='', a='')
        prompts=[prompt]
        return prompts
    def create_prompt_from_ids(self) -> List[List[int]]:
        if self.current_node.is_terminal:
            return []
        partial_solution = []
        node = self.current_node
        while node.parent is not None:
            partial_solution.append(node.state["token_ids"])
            node = node.parent
        prompt=[]
        prompt+=self.root.state['token_ids']
        for token_ids in partial_solution[::-1]:
            prompt+=token_ids
        
        return [prompt]
        
        