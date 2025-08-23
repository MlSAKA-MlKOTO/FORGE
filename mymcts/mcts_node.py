"""
author: lovecambi
email: interfk@gmail.com
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Type

class MCTSNode():
    def __init__(
            self,
            state: Dict[str, str] = None,
            additional_state_keys: List[str] = ["final_answer","text",'sucess','have_sucess_child','token_ids'],
            parent: Optional[MCTSNode] = None,
            children: List[MCTSNode] = None,
            depth: int = 0,
            is_terminal: bool = False,
            reward: Optional[float] = -100,
            tag: str = "0",
            prior: float = 1.0,
            c_puct: float = 1.25,
            __visit_count: int = 0,
            __reward_sum: float = 0):
        if state is None:
            state={}
        if children is None:
            children = []
        self.smiles = ""
        self.state = state
        self.additional_state_keys = additional_state_keys
        self.parent = parent
        self.children = children
        self.depth = depth
        self.is_terminal = is_terminal
        self.reward = reward
        self.tag = tag
        self.prior = prior
        self.c_puct = c_puct
        self.__visit_count = __visit_count
        self.__reward_sum = __reward_sum
        for key in self.additional_state_keys:
            self.state[key] = ""

    def has_children(self) -> bool:
        return len(self.children) > 0

    def q_value(self) -> float:
        if self.__visit_count == 0:
            return 0
        return self.__reward_sum / self.__visit_count

    def visit_count(self) -> int:
        return self.__visit_count

    def update_visit_count(self, count: int) -> None:
        self.__visit_count = count

    def update(self, reward: float) -> None:
        # init value
        if self.reward == -100:
            self.reward = reward
        self.__visit_count += 1
        self.__reward_sum += reward

    def update_recursive(self, value: float, start_node: Type[MCTSNode]) -> None:
        self.update(value)
        if self.tag == start_node.tag:
            return
        self.parent.update_recursive(value, start_node)

    def puct(self) -> float:
        q_value = self.q_value() if self.visit_count() > 0 else 0
        u_value = self.c_puct * self.prior * np.sqrt(self.parent.visit_count()) / (1 + self.visit_count())
        return q_value + u_value
        
