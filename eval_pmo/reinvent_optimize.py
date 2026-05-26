"""ICL-based REINVENT optimization for PMO benchmarks.

Adapts the REINVENT RL loop to use ICL (in-context learning) prompts
with fragment modification format instead of ChemLactica's tag-based format.

Supports both Qwen (ChatML) and ChemLactica/OPT models.

Usage:
    python reinvent_optimize.py \
        --config_default reinvent_hparams.yaml \
        --output_dir result/reinvent_icl
"""

from typing import List, Optional, Tuple
import yaml
import argparse
import os
import sys
import re
import gc
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForCausalLM, AutoTokenizer
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA
from tdc import Oracle
import math
from rl_utils import (
    compute_sequence_logprobs, ExperienceReplayBuffer,
    prepare_rl_batch, topk_filter,
)
sys.path.append('../train')
from qwen3_mol_tokenizer import Qwen3MolTokenizer
RDLogger.DisableLog("rdApp.*")

# wrap_smi = lambda x: f'"{x}"'
wrap_smi = lambda x: f'<start_smiles>{x}<end_smiles>'

# ── ICL prompt construction ─────────────────────────────────────────────────

# These must match build_chembl_opt_data.py exactly

# ICL_INSTRUCTIONS = [
#     "The following examples show successful molecular optimizations for an unknown bioactivity target. Deduce the optimization pattern and apply it to the query molecule.",
#     "Study the optimization examples below for an unknown target. Predict a suitable modification for the query molecule.",
#     "Based on the demonstrated molecular optimizations, propose a modification for the query molecule.",
# ]

ICL_INSTRUCTIONS = [
    "The following examples show successful molecular optimizations for an unknown property. Deduce the optimization pattern and apply it to the query molecule.",
    "Study the optimization examples below. Predict a suitable modification for the query molecule.",
    "Based on the demonstrated molecular optimizations, propose a modification for the query molecule.",
]

DIRECT_INSTRUCTIONS = [
    "Increase the '{oracle_name}' activity of the molecule {src_smi}.",
    "Optimize the molecule {src_smi} to improve '{oracle_name}' activity.",
    "Modify the molecule {src_smi} to improve its '{oracle_name}' activity.",
]

# Demo/query/answer — must match build_chembl_opt_data.py (activity: X.XX) format
DEMO_WITH_VALUE = 'Example {i}: Input: {src_smi} (activity: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi} (activity: {score})'
DEMO_NO_VALUE = 'Example {i}: Input: {src_smi} (activity: {src_score}), Modification: {frag_src} >> {frag_tgt}, Result: {tgt_smi}'
QUERY_TEMPLATE = 'Query: Optimize {src_smi} (activity: {src_score})'

ANSWER_WITH_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi} (activity: {score})"
    "\n"
)
ANSWER_NO_VALUE = (
    "\nModification: {frag_src} >> {frag_tgt}"
    "\nResult: {tgt_smi}"
    "\n"
)

class MolPool:
    """Pool of scored molecules + history of successful modifications for ICL."""

    def __init__(self, max_size=100):
        self.max_size = max_size
        self.entries = {}  # smiles -> score
        self.pair_history = []  # list of {src_smi, tgt_smi, frag_src, frag_tgt, score}

    def add(self, smiles_list, scores):
        for smi, sc in zip(smiles_list, scores):
            if smi not in self.entries or sc > self.entries[smi]:
                self.entries[smi] = sc
        if len(self.entries) > self.max_size:
            sorted_entries = sorted(self.entries.items(), key=lambda x: x[1], reverse=True)
            self.entries = dict(sorted_entries[:self.max_size])

    def add_pair(self, src_smi, tgt_smi, frag_src, frag_tgt, src_score, score):
        """Record a successful modification with before/after scores."""
        self.pair_history.append({
            "src_smi": src_smi,
            "tgt_smi": tgt_smi,
            "frag_src": frag_src,
            "frag_tgt": frag_tgt,
            "src_score": src_score,
            "score": score,
        })
        # Keep sorted by score, deduplicate by tgt_smi
        seen = {}
        for p in self.pair_history:
            key = p["tgt_smi"]
            if key not in seen or p["score"] > seen[key]["score"]:
                seen[key] = p
        self.pair_history = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        self.pair_history = self.pair_history[:self.max_size]

    def get_sorted(self):
        """Return (smiles, score) pairs sorted by score descending."""
        return sorted(self.entries.items(), key=lambda x: x[1], reverse=True)

    def build_icl_demos(self, n_demos, oracle_name, query_smi=None, use_value=True):
        """Build ICL demos from stored pair history.

        Selects demos by mixing high-score pairs and high-delta pairs,
        so the model sees both good absolute results and large improvements.

        Returns (instruction, input_text, query_smi) or None.
        """
        if len(self.pair_history) < 1:
            return None

        n = min(n_demos, len(self.pair_history))
        if n < 1:
            return None

        # Two views: by absolute score and by improvement delta
        by_score = sorted(self.pair_history, key=lambda x: x["score"], reverse=True)
        by_delta = sorted(self.pair_history, key=lambda x: x["score"] - x["src_score"], reverse=True)
        pool_size = min(len(self.pair_history), n * 10) 
        score_pool = by_score[:pool_size]
        delta_pool = by_delta[:pool_size]

        demos = []
        seen_tgt = set()

        def weighted_sample_from_pool(pool, target_count, value_fn, temperature=1.0):
            """
            加权无放回采样
            :param value_fn: 提取用于计算权重的分数值的函数
            :param temperature: 控制分布。>1.0 更趋于随机，<1.0 更趋于选最高分
            """
            if not pool:
                return

            # 1. 提取分数/Delta值
            vals = [value_fn(p) for p in pool]

            # 2. 使用 Softmax 转换为正数权重（减去最大值防止指数爆炸/溢出）
            max_val = max(vals) if vals else 0
            weights = [math.exp((v - max_val) / temperature) for v in vals]

            # 3. 复制列表以实现无放回采样
            pool_candidates = list(pool)
            current_weights = list(weights)

            while pool_candidates and len(demos) < target_count:
                # 根据当前权重进行一次采样
                idx = random.choices(range(len(pool_candidates)), weights=current_weights, k=1)[0]
                
                # 弹出被选中的项，实现无放回 (without replacement)
                p = pool_candidates.pop(idx)
                current_weights.pop(idx)

                # 去重校验
                if p["tgt_smi"] not in seen_tgt:
                    seen_tgt.add(p["tgt_smi"])
                    demos.append(p)

        # Pick ~half from each, deduplicate
        n_score = n // 2
        
        # 先选高分的，权重函数为绝对分数
        weighted_sample_from_pool(score_pool, n_score, value_fn=lambda x: x["score"])
        
        # 再选高delta的，权重函数为提升幅度
        weighted_sample_from_pool(delta_pool, n, value_fn=lambda x: x["score"] - x["src_score"])

        random.shuffle(demos)
        
        # Build demo lines (single-line per demo, matching training data)
        demo_lines = []
        used_smiles = set()

        for i, d in enumerate(demos, 1):
            if use_value:
                line = DEMO_WITH_VALUE.format(
                    i=i,
                    src_smi=wrap_smi(d["src_smi"]),
                    src_score=f"{d['src_score']:.2f}",
                    frag_src=wrap_smi(d["frag_src"]),
                    frag_tgt=wrap_smi(d["frag_tgt"]),
                    tgt_smi=wrap_smi(d["tgt_smi"]),
                    score=f"{d['score']:.2f}",
                )
            else:
                line = DEMO_NO_VALUE.format(
                    i=i,
                    src_smi=wrap_smi(d["src_smi"]),
                    src_score=f"{d['src_score']:.2f}",
                    frag_src=wrap_smi(d["frag_src"]),
                    frag_tgt=wrap_smi(d["frag_tgt"]),
                    tgt_smi=wrap_smi(d["tgt_smi"]),
                )
            demo_lines.append(line)
            used_smiles.add(d["src_smi"])
            used_smiles.add(d["tgt_smi"])

        # Pick query molecule from pool (not in demos)
        if query_smi is None:
            sorted_entries = self.get_sorted()
            candidates = [(smi, sc) for smi, sc in sorted_entries if smi not in used_smiles][:200]
            if candidates:
                # 3. 使用同样的 Softmax 加权采样，让分数越高的分子更有概率成为 Query
                vals = [sc for smi, sc in candidates]
                max_val = max(vals) if vals else 0
                
                # Query 通常需要有比较好的起点，这里的温度可以调低（如 0.5-1.0 之间）以增加头部的权重
                query_temperature = 1.0 
                weights = [math.exp((v - max_val) / query_temperature) for v in vals]

                # query_smi, query_score = random.choices(candidates, weights=weights, k=1)[0]
                query_smi, query_score = random.choice(candidates)
            else:
                query_smi, query_score = random.choice(sorted_entries)
        else:
            query_score = self.entries.get(query_smi, 0.0)

        instruction = random.choice(ICL_INSTRUCTIONS).format(oracle_name=oracle_name)
        demos_text = "\n".join(demo_lines) + "\n\n" + QUERY_TEMPLATE.format(
            src_smi=wrap_smi(query_smi), src_score=f"{query_score:.2f}")

        return instruction, demos_text, query_smi

    def __len__(self):
        return len(self.entries)


# ── Prompt formatting ────────────────────────────────────────────────────────

SYSTEM_PROMPT = "You are a chemist, you should think like a human expert and answer the question"


def format_prompt(instruction, input_text, tokenizer, is_chat_model=False):
    """Format prompt to match train_qwen.py tokenize_function exactly.

    Training format (train_qwen.py line 74-75):
        "<|im_start|>system\\n{PROMPT}<|im_end|>\\n<|im_start|>user\\n{q}\\n{i}<|im_end|>\\n<|im_start|>assistant\\n"
    where q=instruction, i=input.
    """
    if is_chat_model:
        # Match train_qwen.py: q + '\n' + i as user content
        user_content = instruction + '\n' + input_text
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        prompt = f"{instruction}\n\n{input_text}\n"
    return prompt


def format_direct_prompt(src_smi, oracle_name, tokenizer, is_chat_model=False):
    """Fallback prompt when pool has no pair history.

    Training format for direct: instruction="", input=the instruction text.
    """
    # In training data, direct samples have instruction="" and input=the actual instruction
    instruction = ""
    input_text = random.choice(DIRECT_INSTRUCTIONS).format(
        src_smi=wrap_smi(src_smi), oracle_name=oracle_name,
    )
    if is_chat_model:
        user_content = instruction + '\n' + input_text
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        prompt = input_text + "\n"
    return prompt


# ── Output parsing: modification-based ───────────────────────────────────────

def _normalize_dummy(smi):
    """Normalize [*:1] style to [1*] style dummy atoms."""
    return re.sub(r'\[\*:(\d+)\]', r'[\1*]', smi)


def _combine_at_dummies(scaffold_smi, frag_smi):
    """Combine scaffold and fragment by matching [n*] dummy atom labels.

    Both inputs should have matching isotope-labeled dummy atoms, e.g.
    scaffold="[1*]c1ccccc1" + frag="[1*]CF3" → "FC(F)(F)c1ccccc1".
    """
    scaffold_mol = Chem.MolFromSmiles(scaffold_smi)
    frag_mol = Chem.MolFromSmiles(frag_smi)
    if scaffold_mol is None or frag_mol is None:
        return None

    combined = Chem.CombineMols(scaffold_mol, frag_mol)
    rw_mol = Chem.RWMol(combined)

    # Group dummy atoms (atomic num 0) by isotope label
    dummies = {}
    for atom in rw_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            label = atom.GetIsotope()
            dummies.setdefault(label, []).append(atom.GetIdx())

    atoms_to_remove = []
    for label, idxs in dummies.items():
        if len(idxs) != 2:
            return None
        d1, d2 = idxs
        neighbors1 = [n.GetIdx() for n in rw_mol.GetAtomWithIdx(d1).GetNeighbors()]
        neighbors2 = [n.GetIdx() for n in rw_mol.GetAtomWithIdx(d2).GetNeighbors()]
        if not neighbors1 or not neighbors2:
            return None
        rw_mol.AddBond(neighbors1[0], neighbors2[0], Chem.BondType.SINGLE)
        atoms_to_remove.extend([d1, d2])

    for idx in sorted(atoms_to_remove, reverse=True):
        rw_mol.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(rw_mol)
        return Chem.MolToSmiles(rw_mol, canonical=True)
    except Exception:
        return None


def apply_modification(query_smi, frag_src_smi, frag_tgt_smi):
    """Apply fragment modification to query molecule.

    Fragments query_mol with single-cut rdMMPA, finds the cut that
    produces frag_src, then replaces it with frag_tgt via dummy-atom
    recombination.

    Returns new SMILES or None on failure.
    """
    query_mol = Chem.MolFromSmiles(query_smi)
    frag_src_mol = Chem.MolFromSmiles(frag_src_smi)
    frag_tgt_mol = Chem.MolFromSmiles(frag_tgt_smi)
    if query_mol is None or frag_src_mol is None or frag_tgt_mol is None:
        return None

    frag_src_can = Chem.MolToSmiles(frag_src_mol)

    try:
        frags = rdMMPA.FragmentMol(query_mol, maxCuts=1, resultsAsMols=False)
    except Exception:
        return None

    for _, chains_smi in frags:
        if not chains_smi:
            continue
        parts = chains_smi.split(".")
        if len(parts) != 2:
            continue
        for i in range(2):
            part = _normalize_dummy(parts[i])
            try:
                part_mol = Chem.MolFromSmiles(part)
                if part_mol and Chem.MolToSmiles(part_mol) == frag_src_can:
                    scaffold_smi = _normalize_dummy(parts[1 - i])
                    result = _combine_at_dummies(scaffold_smi, frag_tgt_smi)
                    if result:
                        return result
            except Exception:
                continue

    return None


def parse_modification(text: str) -> Optional[Tuple[str, str]]:
    """Parse Modification: "frag_src" >> "frag_tgt" from model output.

    Returns (frag_src, frag_tgt) or None.
    """
    m = re.search(r'Modification:\s*<start_smiles>(.*?)<end_smiles>\s*>>\s*<start_smiles>(.*?)<end_smiles>', text)
    # m = re.search(r'Modification:\s*<start_smiles>([^"]+)<end_smiles>\s*>>\s*"([^"]+)"', text)
    if m:
        frag_src, frag_tgt = m.group(1), m.group(2)
        if Chem.MolFromSmiles(frag_src) and Chem.MolFromSmiles(frag_tgt):
            return frag_src, frag_tgt
    return None


def parse_result_smiles(text: str) -> Optional[str]:
    """Parse Result: "SMILES" from model output. Validates and canonicalizes."""
    m = re.search(r'Result:\s*<start_smiles>(.*?)<end_smiles>', text)
    if m:
        smi = m.group(1)
        mol = Chem.MolFromSmiles(smi)
        if mol:
            return Chem.MolToSmiles(mol, canonical=True)
    return None


# ── Oracle wrapper ───────────────────────────────────────────────────────────

class PMO_Oracle:
    def __init__(self, oracle, max_oracle_calls: int = 10000):
        self.max_oracle_calls = max_oracle_calls
        self.mol_buffer = {}
        self.oracle = oracle

    def __call__(self, smiles_list: List[str]):
        scores = []
        for smi in smiles_list:
            if smi in self.mol_buffer:
                scores.append(self.mol_buffer[smi][0])
            else:
                sc = float(self.oracle(smi))
                self.mol_buffer[smi] = [sc, len(self.mol_buffer) + 1]
                if len(self.mol_buffer) % 100 == 0:
                    self.log_intermediate()
                scores.append(sc)
        return scores

    def log_intermediate(self):
        scores = [v[0] for v in self.mol_buffer.values()][-self.max_oracle_calls:]
        top = sorted(scores, reverse=True)[:100]
        n = len(self.mol_buffer)
        print(
            f"{n}/{self.max_oracle_calls} | "
            f"top1: {top[0]:.3f} | "
            f"top10: {np.mean(top[:10]):.3f} | "
            f"top100: {np.mean(top):.3f}"
        )

    def __len__(self):
        return len(self.mol_buffer)

    @property
    def budget(self):
        return self.max_oracle_calls

    @property
    def finish(self):
        return len(self.mol_buffer) >= self.max_oracle_calls

    def save(self, path):
        with open(path, "w") as f:
            yaml.dump(self.mol_buffer, f)


# ── REINVENT optimization loop ───────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reinvent_optimize(agent, prior, tokenizer, oracle, config):
    """Run REINVENT-style RL optimization with ICL prompts."""
    rc = config["reinvent"]
    device = config["device"]
    prior_device = config.get("prior_device", device)
    oracle_name = config["current_oracle_name"]
    is_chat_model = config.get("is_chat_model", False)
    n_demos = config.get("n_demos", 5)
    log_path = config.get("log_dir", "reinvent_icl.log")
    file = open(log_path, "w")

    pool = MolPool(max_size=config["pool_size"])
    replay_buffer = ExperienceReplayBuffer(max_size=rc["replay_buffer_size"])

    # Plateau-triggered update: skip optimizer.step() while max_score is still
    # improving. Defaults preserve original behavior (always update).
    warmup_steps = rc.get("warmup_steps", 0)
    plateau_patience = rc.get("plateau_patience", 0)
    plateau_threshold = rc.get("plateau_threshold", 1e-3)

    optimizer = torch.optim.AdamW(
        agent.parameters(), lr=rc["learning_rate"], weight_decay=0.1,
    )

    temperature = config["generation_temperature"][0]
    gen_config = dict(config["generation_config"])
    gen_config["temperature"] = temperature
    # Override eos_token_id from tokenizer (yaml value 20 is OPT-specific)
    if is_chat_model:
        # Qwen: stop at <|im_end|> or <|endoftext|>
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [tokenizer.eos_token_id]
        if im_end_id != tokenizer.eos_token_id:
            eos_ids.append(im_end_id)
        gen_config["eos_token_id"] = eos_ids
    else:
        gen_config["eos_token_id"] = tokenizer.eos_token_id
    max_score = 0
    step = 0

    # Bootstrap pool with ZINC molecules
    from tdc.generation import MolGen
    zinc_smiles = MolGen(name="ZINC").get_data()["smiles"].tolist()[:100]
    boot_scores = oracle(zinc_smiles)
    pool.add(zinc_smiles, boot_scores)
    max_score = max(boot_scores)
    best_score_for_plateau = max_score
    
    print(f"Bootstrap: {len(pool)} molecules from ZINC, max_score={max_score:.4f}")
    plateau_counter = 0
    micro_bs = rc.get("micro_batch_size", 4)

    while not oracle.finish:
        agent.eval()
        batch_size = config["generation_batch_size"]

        # ── 1. Build prompts ──────────────────────────────────────────────
        prompts = []
        query_smiles_list = []
        pool_sorted = pool.get_sorted()

        for _ in range(batch_size):
            if len(pool.pair_history) >= 100:
                # ICL mode: build demos from successful modification history
                result = pool.build_icl_demos(n_demos, oracle_name)
                if result:
                    instruction, demos_text, query_smi = result
                    prompt = format_prompt(instruction, demos_text, tokenizer, is_chat_model)
                    # import pdb;pdb.set_trace()
                    prompts.append(prompt)
                    query_smiles_list.append(query_smi)
                    continue

            # Direct mode fallback
            query_smi = random.choice([s for s, _ in pool_sorted]) if pool_sorted else "c1ccccc1"
            prompt = format_direct_prompt(query_smi, oracle_name, tokenizer, is_chat_model)
            prompts.append(prompt)
            query_smiles_list.append(query_smi)

        # ── 2. Generate (mini-batched) ────────────────────────────────────
        gen_micro_bs = rc.get("gen_micro_batch_size", micro_bs)
        max_ctx = config.get("max_context_length", 2048) - gen_config["max_new_tokens"]
        output_texts = []          # full decoded text (prompt+completion), pad stripped
        completion_texts = []      # decoded completion only
        prompt_decoded_texts = []  # decoded prompt only (matches what tokenizer round-trips)
        for gb in range(0, len(prompts), gen_micro_bs):
            gb_prompts = prompts[gb:gb + gen_micro_bs]
            data = tokenizer(gb_prompts, return_tensors="pt", padding=True).to(device)
            if "token_type_ids" in data:
                del data["token_type_ids"]
            for key in data:
                data[key] = data[key][:, -max_ctx:]
            input_len = data["input_ids"].shape[1]
            with torch.no_grad():
                output = agent.generate(**data, **gen_config)

            # Split by token boundary: first input_len tokens are the (left-padded) prompt
            prompt_ids = output[:, :input_len]
            # Decode FULL sequence to avoid Qwen3MolTokenizer.convert_tokens_to_string
            # silently swallowing <smi>X tokens when gen_ids starts mid-molecule
            # (i.e. when <start_smiles> ends up on the prompt side of the split).
            decoded_full = tokenizer.batch_decode(output, skip_special_tokens=False)
            decoded_prompts = tokenizer.batch_decode(prompt_ids, skip_special_tokens=False)
            pad_tok = tokenizer.pad_token or ""
            for df, dp in zip(decoded_full, decoded_prompts):
                df_clean = df.replace(pad_tok, "") if pad_tok else df
                df_clean = df_clean.replace('<smi>', '')
                dp_clean = dp.replace(pad_tok, "") if pad_tok else dp
                dp_clean = dp_clean.replace('<smi>', '')
                # Locate boundary by stripping the prompt prefix from the full text
                if df_clean.startswith(dp_clean):
                    dg = df_clean[len(dp_clean):]
                else:
                    # Fallback: split at assistant marker
                    marker = "<|im_start|>assistant\n"
                    if marker in df_clean:
                        dg = df_clean.split(marker, 1)[1]
                        dp_clean = df_clean[: df_clean.index(marker) + len(marker)]
                    else:
                        dg = df_clean[len(dp_clean):]
                dg_trim = dg.split('<|endoftext|>')[0]
                
                prompt_decoded_texts.append(dp_clean)
                completion_texts.append(dg_trim)
                output_texts.append(dp_clean + dg_trim)
            # import pdb;pdb.set_trace()
            del data, output
            gc.collect()
            torch.cuda.empty_cache()

        # ── 3. Parse model output directly ───────────────────────────
        molecules = []  # (smi, prompt, completion, query_smi, frag_src, frag_tgt)
        mol_prompts = []
        mol_completions = []
        sminone=0
        smirepeat=0
        for i, text in enumerate(output_texts):
            # Parse Result SMILES from completion only (avoids matching demo lines in prompt)
            completion = completion_texts[i]
            smi = parse_result_smiles(completion)
            if smi is None:
                sminone+=1
                
                continue
            if smi in oracle.mol_buffer:
                smirepeat+=1
                continue
            if any(s == smi for s, _, _, _, _, _ in molecules):
                smirepeat+=1
                continue

            # Also parse modification for pair history (optional, best-effort)
            mod = parse_modification(completion)
            frag_src = mod[0] if mod else ""
            frag_tgt = mod[1] if mod else ""

            # Use the round-tripped decoded prompt so prompt_lengths in
            # prepare_rl_batch line up exactly with the generated tokens.
            prompt_text = prompt_decoded_texts[i]
            molecules.append((smi, prompt_text, completion, query_smiles_list[i], frag_src, frag_tgt))
            mol_prompts.append(prompt_text)
            mol_completions.append(completion)
        # if sminone:
        #     import pdb;pdb.set_trace()
        print(len(output_texts),'sminone',sminone,'smirepeat',smirepeat)
        if not molecules:
            continue

        # ── 4. Score ──────────────────────────────────────────────────────
        smiles_list = [s for s, _, _, _, _, _ in molecules]
        oracle_scores = oracle(smiles_list)
        oracle.save(config["log_dir"].replace('.log', '.yaml'))
        if oracle.finish:
            break

        # ── 5. Top-k filter ───────────────────────────────────────────────
        top_smiles, top_scores, top_idx = topk_filter(smiles_list, oracle_scores, rc["top_k"])
        if not top_idx:
            continue
        # import pdb;pdb.set_trace()
        top_prompts = [mol_prompts[i] for i in top_idx]
        top_completions = [mol_completions[i] for i in top_idx]
        max_score = max(max_score, max(top_scores))

        # Track plateau: count steps since last meaningful improvement.
        if max_score > best_score_for_plateau + plateau_threshold:
            best_score_for_plateau = max_score
            plateau_counter = 0
        else:
            plateau_counter += 1
        should_update = (step >= warmup_steps) and (plateau_counter >= plateau_patience)

        # ── 6. Update pool + store successful pairs ─────────────────────
        pool.add(top_smiles, top_scores)
        for idx, sc in zip(top_idx, top_scores):
            smi, _, _, q_smi, fs, ft = molecules[idx]
            q_score = oracle.mol_buffer.get(q_smi, [0.0])[0]
            pool.add_pair(q_smi, smi, fs, ft, q_score, sc)

        file.write(
            f"step {step}: top_score={max_score:.4f}, n_unique={len(molecules)}, "
            f"budget={len(oracle)}, update={should_update}, plateau_cnt={plateau_counter}\n"
        )


        # # ── 7-8. Prior logprobs (always) + agent training (conditional) ──
        # max_seq = config.get("max_context_length", 2048)
        # n_top = len(top_smiles)
        # n_micro = (n_top + micro_bs - 1) // micro_bs

        # if should_update:
        #     agent.train()
        #     optimizer.zero_grad()
        # else:
        #     agent.eval()

        # all_prior_logprobs = []  # for replay buffer storage
        # total_loss = 0.0
        # total_reinvent = 0.0
        # # import pdb;pdb.set_trace()
        # for mb in range(n_micro):
        #     s = mb * micro_bs
        #     e = min(s + micro_bs, n_top)
        #     mb_prompts = top_prompts[s:e]
        #     mb_completions = top_completions[s:e]
        #     mb_scores = top_scores[s:e]
        #     mb_batch = prepare_rl_batch(
        #         mb_prompts, mb_completions, tokenizer,
        #         max_seq_length=max_seq, device=device,
        #     )
            
        #     with torch.no_grad():
        #         if prior_device != device:
        #             prior_ids = mb_batch["input_ids"].to(prior_device)
        #             prior_mask = mb_batch["attention_mask"].to(prior_device)
        #             prior_pl = mb_batch["prompt_lengths"].to(prior_device)
        #             mb_prior_lp = compute_sequence_logprobs(
        #                 prior, prior_ids, prior_mask, prior_pl,
        #             ).to(device)
        #             del prior_ids, prior_mask, prior_pl
        #         else:
        #             mb_prior_lp = compute_sequence_logprobs(
        #                 prior, mb_batch["input_ids"], mb_batch["attention_mask"],
        #                 mb_batch["prompt_lengths"],
        #             )
        #     all_prior_logprobs.extend(mb_prior_lp.detach().cpu().tolist())

        #     if should_update:
        #         mb_agent_lp = compute_sequence_logprobs(
        #             agent, mb_batch["input_ids"], mb_batch["attention_mask"],
        #             mb_batch["prompt_lengths"],
        #         )
        #         mb_scores_t = torch.tensor(mb_scores, dtype=torch.float32, device=device)
        #         mb_augmented = mb_prior_lp + rc["sigma"] * mb_scores_t
        #         mb_reinvent = torch.pow(mb_augmented - mb_agent_lp, 2).mean()
        #         mb_entropy = -(1.0 / (mb_agent_lp.clamp(max=-0.01))).mean()
        #         mb_loss = (mb_reinvent + rc["lambda_penalty"] * mb_entropy) / n_micro

        #         mb_loss.backward()
        #         total_loss += mb_loss.item() * n_micro
        #         total_reinvent += mb_reinvent.item()
        #         del mb_agent_lp

        #     del mb_batch, mb_prior_lp
        #     gc.collect()
        #     torch.cuda.empty_cache()

        # # ── 9. Experience replay (only when training) ────────────────────
        # if should_update and len(replay_buffer) >= rc["replay_sample_size"]:
        #     replay_entries = replay_buffer.sample(rc["replay_sample_size"])
        #     r_prompts = [en["prompt_text"] for en in replay_entries]
        #     r_completions = [en["completion"] for en in replay_entries]
        #     r_scores = [en["score"] for en in replay_entries]
        #     r_priors = [en["prior_logprob"] for en in replay_entries]
        #     n_r = len(replay_entries)
        #     n_r_micro = (n_r + micro_bs - 1) // micro_bs

        #     for rmb in range(n_r_micro):
        #         rs = rmb * micro_bs
        #         re_ = min(rs + micro_bs, n_r)
        #         r_batch = prepare_rl_batch(
        #             r_prompts[rs:re_], r_completions[rs:re_], tokenizer,
        #             max_seq_length=max_seq, device=device,
        #         )
        #         # import pdb;pdb.set_trace()
        #         r_agent_lp = compute_sequence_logprobs(
        #             agent, r_batch["input_ids"], r_batch["attention_mask"],
        #             r_batch["prompt_lengths"],
        #         )
        #         r_sc = torch.tensor(r_scores[rs:re_], dtype=torch.float32, device=device)
        #         r_pr = torch.tensor(r_priors[rs:re_], dtype=torch.float32, device=device)
        #         r_aug = r_pr + rc["sigma"] * r_sc
        #         r_loss = torch.pow(r_aug - r_agent_lp, 2).mean() / n_r_micro
        #         r_loss.backward()
        #         total_loss += r_loss.item() * n_r_micro

        #         del r_batch, r_agent_lp
        #         gc.collect()
        #         torch.cuda.empty_cache()
        #     # import pdb;pdb.set_trace()
        # # ── 10. Store in replay buffer (always — keeps growing in warmup) ──
        # for smi, sc, plp, pt, comp in zip(
        #     top_smiles, top_scores,
        #     all_prior_logprobs, top_prompts, top_completions,
        # ):
        #     replay_buffer.add([{
        #         "smiles": smi, "score": sc,
        #         "prior_logprob": plp, "prompt_text": pt,
        #         "completion": comp,
        #     }])

        # # ── 11. Gradient step (conditional) ──────────────────────────────
        # if should_update:
        #     clip_grad_norm_(agent.parameters(), rc["max_grad_norm"])
        #     optimizer.step()
        #     plateau_counter = 0  # cooldown after update
        #     file.write(f"  loss={total_loss:.4f} reinvent={total_reinvent:.4f}\n")
        #     print(f"Step {step} | UPDATE | loss={total_loss:.4f} | budget={len(oracle)} | max_score={max_score:.4f}")
        # else:
        #     in_warmup = step < warmup_steps
        #     print(f"Step {step} | skip (warmup={in_warmup}, plateau_cnt={plateau_counter}) | budget={len(oracle)} | max_score={max_score:.4f}")

        # ── 12. Anneal temperature ────────────────────────────────────────
        if oracle.budget > config["num_gens_per_iter"]:
            gen_config["temperature"] += (
                config["num_gens_per_iter"]
                / (oracle.budget - config["num_gens_per_iter"])
                * (config["generation_temperature"][1] - config["generation_temperature"][0])
            )
            gen_config["temperature"] = min(
                gen_config["temperature"], config["generation_temperature"][1],
            )

        step += 1
        gc.collect()
        torch.cuda.empty_cache()

    file.close()


# ── Entry point ──────────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_default", type=str, required=True)
    parser.add_argument("--n_runs", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    config = yaml.safe_load(open(args.config_default))
    os.makedirs(args.output_dir, exist_ok=True)

    # Detect model type
    checkpoint = config["checkpoint_path"]
    is_chat = "qwen" in checkpoint.lower() or "chat" in checkpoint.lower()
    config["is_chat_model"] = config.get("is_chat_model", is_chat)
    print(f"Model: {checkpoint}")
    print(f"Chat model: {config['is_chat_model']}")

    # Load prior (frozen) on prior_device, agent will go on device
    agent_device = config["device"]
    prior_device = config.get("prior_device", agent_device)
    print(f"Agent device: {agent_device}, Prior device: {prior_device}")

    prior = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16,
    ).to(prior_device)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False

    # tokenizer = AutoTokenizer.from_pretrained(
    #     config.get("tokenizer_path", checkpoint),
    #     padding_side="left",
    # )
    tokenizer = Qwen3MolTokenizer.from_pretrained(
        config.get("tokenizer_path", checkpoint),
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    seeds = config.get("seeds", [1, 2, 3])
    oracle_names = config.get("oracle_names", ["qed"])

    for name in oracle_names:
        for s in seeds:
            set_seed(s)
            config["current_oracle_name"] = name

            agent = AutoModelForCausalLM.from_pretrained(
                checkpoint, torch_dtype=torch.bfloat16,
            ).to(agent_device)

            oracle = PMO_Oracle(
                Oracle(name=name),
                max_oracle_calls=config.get("max_oracle_calls", 10000),
            )
            config["log_dir"] = os.path.join(args.output_dir, f"reinvent_icl_{name}_{s}.log")

            print(f"\n{'='*60}")
            print(f"REINVENT-ICL | oracle={name} | seed={s}")
            print(f"{'='*60}")

            reinvent_optimize(agent, prior, tokenizer, oracle, config)
            oracle.save(os.path.join(args.output_dir, f"reinvent_icl_{name}_{s}.yaml"))

            del agent
            gc.collect()
            torch.cuda.empty_cache()
