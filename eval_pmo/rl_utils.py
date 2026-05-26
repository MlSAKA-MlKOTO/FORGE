"""Shared utilities for REINVENT and GRPO test-time training."""

import numpy as np
import torch
import torch.nn.functional as F


def compute_sequence_logprobs(model, input_ids, attention_mask, prompt_lengths):
    """Compute sequence-level log probabilities for completions only.

    Args:
        model: CausalLM model.
        input_ids: (B, L) token ids.
        attention_mask: (B, L) attention mask.
        prompt_lengths: (B,) length of the prompt portion for each sequence.

    Returns:
        (B,) tensor of summed log probs over completion tokens.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    # Shift: logits[t] predicts input_ids[t+1]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(2)).squeeze(2)

    # Build completion mask: positions >= prompt_length (shifted by 1 for the shift)
    B, L = shift_labels.shape
    positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
    # After shift, position t corresponds to predicting token at position t+1.
    # We want to include tokens where (t+1) >= prompt_length, i.e. t >= prompt_length - 1.
    completion_mask = (positions >= (prompt_lengths.unsqueeze(1) - 1)).float()
    completion_mask = completion_mask * attention_mask[:, 1:]

    return (token_log_probs * completion_mask).sum(dim=1)


def compute_per_token_logprobs(model, input_ids, attention_mask, logits_to_keep):
    """Compute per-token log probabilities for the last `logits_to_keep` tokens.

    Follows the same pattern as mygrpo.py:_get_per_token_logps.

    Args:
        model: CausalLM model.
        input_ids: (B, L) token ids.
        attention_mask: (B, L) attention mask.
        logits_to_keep: number of completion tokens to return log probs for.

    Returns:
        (B, logits_to_keep) tensor of per-token log probs.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    # Take logits that predict the last logits_to_keep tokens
    logits = logits[:, -(logits_to_keep + 1):-1, :]
    logits = logits[:, -logits_to_keep:]
    target_ids = input_ids[:, -logits_to_keep:]
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(2, target_ids.unsqueeze(2)).squeeze(2)


class ExperienceReplayBuffer:
    """Priority replay buffer that keeps the top-scoring unique molecules.

    Stores dicts with keys: smiles, score, prior_logprob, prompt_text.
    """

    def __init__(self, max_size=100):
        self.max_size = max_size
        self.memory = []

    def add(self, entries):
        """Add entries and keep top-max_size unique by SMILES, sorted by score."""
        self.memory.extend(entries)
        # Deduplicate by SMILES, keeping highest-scoring entry
        seen = {}
        for entry in self.memory:
            smi = entry["smiles"]
            if smi not in seen or entry["score"] > seen[smi]["score"]:
                seen[smi] = entry
        self.memory = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        self.memory = self.memory[:self.max_size]

    def sample(self, n):
        """Score-proportional sampling without replacement."""
        if len(self.memory) == 0 or n <= 0:
            return []
        n = min(n, len(self.memory))
        scores = np.array([e["score"] + 1e-10 for e in self.memory])
        probs = scores / scores.sum()
        indices = np.random.choice(len(self.memory), size=n, replace=False, p=probs)
        return [self.memory[i] for i in indices]

    def __len__(self):
        return len(self.memory)


import torch

def prepare_rl_batch(prompts, completions, tokenizer, max_seq_length, device):
    """Tokenize prompt and completion separately, merge, and apply left-padding.

    Args:
        prompts: list of prompt strings.
        completions: list of completion strings (SMILES with tags).
        tokenizer: tokenizer with padding_side="left".
        max_seq_length: maximum sequence length to truncate to.
        device: torch device.

    Returns:
        dict with input_ids, attention_mask, prompt_lengths (all on device).
    """
    # 1. 分别 Tokenize prompts 和 completions
    prompt_encodings = tokenizer(prompts, add_special_tokens=False)
    completion_encodings = tokenizer(completions, add_special_tokens=False)

    features = []
    prompt_lengths_list = []

    # 2. 拼接 tokens 并进行截断 (Truncation)
    for p_ids, c_ids in zip(prompt_encodings["input_ids"], completion_encodings["input_ids"]):
        combined_ids = p_ids + c_ids
        
        # 截断到 max_seq_length
        if len(combined_ids) > max_seq_length:
            combined_ids = combined_ids[:max_seq_length]
            
        features.append({"input_ids": combined_ids})
        
        # 记录 prompt 的实际长度（防止极端情况下 prompt 长度本身超过了 max_seq_length）
        prompt_lengths_list.append(min(len(p_ids), max_seq_length))

    # 3. 使用 tokenizer.pad 进行统一的 Padding
    # 注意：这里会自动读取 tokenizer.padding_side="left" 的设定
    batch = tokenizer.pad(
        features,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]

    # 4. 计算左填充后的 adjusted_prompt_lengths
    actual_lengths = attention_mask.sum(dim=1).tolist()
    total_length = input_ids.shape[1]
    
    adjusted_prompt_lengths = []
    for pl, al in zip(prompt_lengths_list, actual_lengths):
        # 左填充偏移量 = 总长度 - 实际 token 长度
        padding_offset = total_length - al
        # 最终 prompt 结束的位置 = 偏移量 + prompt 原本的长度
        adjusted_prompt_lengths.append(padding_offset + pl)
    
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "prompt_lengths": torch.tensor(adjusted_prompt_lengths, device=device),
        'actual_prompt_lengths_list':prompt_lengths_list
    }


def topk_filter(smiles_list, scores, k):
    """Return the top-k entries by score.

    Args:
        smiles_list: list of SMILES strings.
        scores: list or array of float scores.
        k: number of top entries to keep.

    Returns:
        (top_smiles, top_scores, top_indices) as lists.
    """
    if len(smiles_list) == 0:
        return [], [], []
    scores = np.array(scores)
    k = min(k, len(scores))
    indices = np.argsort(scores)[::-1][:k]
    top_smiles = [smiles_list[i] for i in indices]
    top_scores = scores[indices].tolist()
    return top_smiles, top_scores, indices.tolist()
