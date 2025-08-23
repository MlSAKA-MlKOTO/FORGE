"""
author: lovecambi
email: interfk@gmail.com
"""

from typing import List, Optional, Literal

from dataclasses import dataclass, field
from omegaconf import II

@dataclass
class BaseConfig:

    model_dir: Optional[str] = field(
        default=None, metadata={"help": "llm model dir"}
    )
    tokenizer_dir: Optional[str] = field(
        default='/home/v-qingczhang/containers/v-qingczhang/model/train_all_multi_turn_no_frag', metadata={"help": "llm tokenizer dir"}
    )
    few_shot_path: Optional[str] = field(
        default=None, metadata={"help": "few shot data json"}
    )
    num_few_shot: int = field(
        default=2, metadata={"help": "the number of few-shot examples"}
    )

    # vllm args
    temperature: float = field(
        default=0.7, metadata={"help": "control diversity of llm generation"}
    )
    top_p: float = field(
        default=1.0, metadata={"help": "Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to 1 to consider all tokens."}
    )
    top_k: float = field(
        default=-1.0, metadata={"help": "Float that controls the probability of other highly-scored candidates to be chosen"}
    )
    use_beam_search: bool = field(
        default=False, metadata={"help": "whether to enable beam search decoding"}
    )
    best_of: int = field(
        default=1, metadata={"help": "Integer that controls the number of candidate considered in the beam search decoding process"}
    )
    max_tokens: int = field(
        default=2000, metadata={"help": "Maximum number of tokens to generate per output sequence."}
    )
    seed: Optional[int] = field(
        default=42, metadata={"help": "seed of llm generation for reproducible"}
    )
    swap_space: Optional[int] = field(
        default=8, metadata={"help": "swap space for vllm"}
    )
    n_generate_sample: int = field(
        default=1, metadata={"help": "how many samples generated for each step. B2 in paper."}
    )
    stop: Optional[List[int]] = field(
        default=None, metadata={"help": "possible stop tokens for each step"}
    )

    # mcts args
    max_depth: int = field(
        default=4, metadata={"help": "maximum depth of the tree, ie., maximum steps of completion."}
    )
    iterations: int = field(
        default=1, metadata={"help": "number of simulations in mcts"}
    )

    positive_reward: float = field(
        default=1.0, metadata={"help": "reward for positive example"}
    )
    negative_reward: float = field(
        default=-1.0, metadata={"help": "reward for negative example"}
    )
    c_puct: float = field(
        default=1.5, metadata={"help": "weight of c_puct in mcts"}
    )



