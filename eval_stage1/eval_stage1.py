"""
Stage 1 evaluation: run vLLM inference on test set and compute metrics per task type.

Usage:
    # Full evaluation with default config
    python eval_stage1.py

    # Custom config / override model
    python eval_stage1.py --config eval_config.yaml --model_path /path/to/model

    # Only evaluate specific tasks
    python eval_stage1.py --tasks ranking vulnerability

    # Skip inference, just re-compute metrics on saved predictions
    python eval_stage1.py --recompute_only results/qwenatom+stage1_final_train_20260427_170333_preds.json
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

# Add parent for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'train'))

from eval_metrics import (
    RANKING_TASKS, VULNERABILITY_TASKS,
    compute_metrics, aggregate_metrics,
)
from ..train.qwen3_mol_tokenizer import Qwen3MolTokenizer


def normalize_smi_tags(text: str) -> str:
    """Convert <start_smiles>...<end_smiles> wraps to quoted form so existing parsers work."""
    for stop in ("<|im_end|>", "<|endoftext|>"):
        if stop in text:
            text = text.split(stop)[0]
    return text.replace('<start_smiles>', '"').replace('<end_smiles>', '"').replace('<smi>', '')


# ---------------------------------------------------------------------------
# Prompt construction (same as training)
# ---------------------------------------------------------------------------

def build_prompt(instruction: str, input_text: str, system_prompt: str) -> str:
    """Build ChatML prompt matching Qwen training format."""
    user_content = instruction
    if input_text:
        user_content += "\n" + input_text

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt


# ---------------------------------------------------------------------------
# vLLM inference
# ---------------------------------------------------------------------------

def run_vllm_inference(model_path, prompts, vllm_cfg, gen_cfg):
    """Run batched inference with vLLM. Returns list of generated texts."""
    from vllm import LLM, SamplingParams

    tokenizer = Qwen3MolTokenizer.from_pretrained(model_path)

    llm = LLM(
        model=model_path,
        tensor_parallel_size=vllm_cfg.get('tensor_parallel_size', 1),
        max_model_len=vllm_cfg.get('max_model_len', 2048),
        gpu_memory_utilization=vllm_cfg.get('gpu_memory_utilization', 0.9),
        trust_remote_code=True,
        skip_tokenizer_init=True,
    )

    stop_token_ids = []
    for s in ["<|im_end|>", "<|endoftext|>"]:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            stop_token_ids.append(ids[0])

    sampling_params = SamplingParams(
        temperature=gen_cfg.get('temperature', 0),
        max_tokens=gen_cfg.get('max_tokens', 1024),
        top_p=gen_cfg.get('top_p', 1.0),
        stop_token_ids=stop_token_ids,
    )

    prompt_token_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    outputs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prompt_token_ids],
        sampling_params,
    )
    outputs = sorted(outputs, key=lambda x: int(x.request_id))
    results = []
    for out in outputs:
        text = tokenizer.decode(out.outputs[0].token_ids, skip_special_tokens=False)
        for stop in ["<|im_end|>", "<|endoftext|>"]:
            if stop in text:
                text = text.split(stop)[0]
        results.append(text.strip())
    return results


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test_data(path, tasks=None, max_per_task=-1, seed=42,
                   max_tokens=None, tokenizer=None, system_prompt=None):
    """Load test data, optionally filter by task, token length, and subsample.

    Args:
        max_tokens: If set, discard samples whose full prompt + gold output
                    exceeds this many tokens. Requires tokenizer.
        tokenizer: HuggingFace tokenizer for token counting.
        system_prompt: System prompt used in eval (for accurate token counting).
    """
    import random
    random.seed(seed)

    with open(path) as f:
        data = json.load(f)

    # Filter by token length
    if max_tokens and tokenizer:
        if system_prompt is None:
            system_prompt = "You are a chemist, you should think like a human expert and answer the question"
        filtered = []
        n_dropped = 0
        for d in data:
            prompt = build_prompt(d['instruction'], d['input'], system_prompt)
            full_text = prompt + d['output']
            n_tok = len(tokenizer.encode(full_text))
            if n_tok <= max_tokens:
                filtered.append(d)
            else:
                n_dropped += 1
        if n_dropped > 0:
            print(f"Filtered out {n_dropped} samples exceeding {max_tokens} tokens "
                  f"({len(filtered)} remaining)")
        data = filtered

    # Group by task
    by_task = defaultdict(list)
    for d in data:
        by_task[d['task']].append(d)

    # Filter tasks
    if tasks:
        by_task = {k: v for k, v in by_task.items() if k in set(tasks)}

    # Subsample
    result = []
    for task, samples in sorted(by_task.items()):
        if 0 < max_per_task < len(samples):
            samples = random.sample(samples, max_per_task)
        result.extend(samples)

    return result


# ---------------------------------------------------------------------------
# Metrics recomputation from saved predictions
# ---------------------------------------------------------------------------

def recompute_from_file(pred_path):
    """Load saved predictions and recompute metrics."""
    with open(pred_path) as f:
        records = json.load(f)

    by_task = defaultdict(list)
    for r in records:
        task = r['task']
        m = compute_metrics(normalize_smi_tags(r['prediction']),
                            normalize_smi_tags(r['gold']), task)
        by_task[task].append(m)

    return {task: aggregate_metrics(ms) for task, ms in sorted(by_task.items())}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Stage 1 Evaluation')
    parser.add_argument('--config', default=str(Path(__file__).parent / 'eval_config.yaml'))
    parser.add_argument('--model_path', default=None, help='Override model path')
    parser.add_argument('--tasks', nargs='+', default=None, help='Only evaluate these task types')
    parser.add_argument('--max_samples', type=int, default=None, help='Override max_samples_per_task')
    parser.add_argument('--recompute_only', default=None, help='Skip inference, recompute metrics from saved predictions')
    parser.add_argument('--output_name', default=None, help='Custom output filename prefix')
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.recompute_only:
        print(f"Recomputing metrics from {args.recompute_only}")
        results = recompute_from_file(args.recompute_only)
        print_results(results)
        return

    model_path = args.model_path or cfg['model_path']
    max_per_task = args.max_samples if args.max_samples is not None else cfg.get('max_samples_per_task', -1)
    max_model_len = cfg.get('vllm', {}).get('max_model_len', 8192)
    system_prompt = cfg.get('system_prompt', 'You are a chemist, you should think like a human expert and answer the question')

    # Load tokenizer for token-length filtering
    tokenizer = Qwen3MolTokenizer.from_pretrained(model_path)

    # Load data (filter out samples that exceed max_model_len)
    print(f"Loading test data from {cfg['test_data']}")
    # Reserve max_tokens for generation; prompt must fit in the rest
    max_prompt_tokens = max_model_len - cfg.get('generation', {}).get('max_tokens', 1024)
    data = load_test_data(
        cfg['test_data'],
        tasks=args.tasks,
        max_per_task=max_per_task,
        seed=cfg.get('seed', 42),
        max_tokens=max_prompt_tokens,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
    )

    # Report task distribution
    task_counts = defaultdict(int)
    for d in data:
        task_counts[d['task']] += 1
    print(f"Loaded {len(data)} samples:")
    for t, c in sorted(task_counts.items()):
        print(f"  {t}: {c}")

    # Build prompts
    prompts = [build_prompt(d['instruction'], d['input'], system_prompt) for d in data]

    # Run inference
    print(f"\nRunning inference with model: {model_path}")
    t0 = time.time()
    predictions = run_vllm_inference(model_path, prompts, cfg.get('vllm', {}), cfg.get('generation', {}))
    elapsed = time.time() - t0
    print(f"Inference done in {elapsed:.1f}s ({len(predictions)/elapsed:.1f} samples/s)")

    # Compute metrics
    by_task = defaultdict(list)
    records = []
    for d, pred in zip(data, predictions):
        task = d['task']
        gold = normalize_smi_tags(d['output'])
        pred_norm = normalize_smi_tags(pred)
        m = compute_metrics(pred_norm, gold, task)
        by_task[task].append(m)
        records.append({
            'task': task,
            'instruction': d['instruction'],
            'input': d['input'],
            'gold': d['output'],
            'prediction': pred,
            'metrics': m,
        })

    results = {task: aggregate_metrics(ms) for task, ms in sorted(by_task.items())}

    # Save
    output_dir = Path(cfg.get('output_dir', 'results'))
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_name or Path(model_path).name
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    pred_path = output_dir / f"{prefix}_{timestamp}_preds.json"
    with open(pred_path, 'w') as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"\nPredictions saved to {pred_path}")

    metrics_path = output_dir / f"{prefix}_{timestamp}_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to {metrics_path}")

    print_results(results)


def print_results(results: dict):
    """Pretty-print evaluation results."""
    print("\n" + "=" * 80)
    print("STAGE 1 EVALUATION RESULTS")
    print("=" * 80)

    # Group by task category
    categories = {
        'Ranking': sorted([t for t in results if t in RANKING_TASKS]),
        'Vulnerability': sorted([t for t in results if t in VULNERABILITY_TASKS]),
        'Decomposition': [t for t in results if t == 'decomposition'],
        'Molecule Design': [t for t in results if t == 'molecule_design'],
    }

    for cat_name, tasks in categories.items():
        if not tasks:
            continue
        print(f"\n--- {cat_name} ---")
        for task in tasks:
            m = results[task]
            print(f"\n  {task}:")
            for k, v in sorted(m.items()):
                print(f"    {k:20s} {v:.4f}")

    # Summary table for ranking tasks
    ranking_tasks = categories.get('Ranking', [])
    if ranking_tasks:
        print("\n--- Ranking Summary ---")
        header = f"{'Task':<35s} {'Tau':>7s} {'Rho':>7s} {'NDCG':>7s} {'Top1':>7s} {'EM':>7s}"
        print(header)
        print("-" * len(header))
        for task in ranking_tasks:
            m = results[task]
            print(f"{task:<35s} {m.get('kendall_tau',0):.4f}  {m.get('spearman_rho',0):.4f}  "
                  f"{m.get('ndcg',0):.4f}  {m.get('top1_acc',0):.4f}  {m.get('exact_match',0):.4f}")

    # Summary for vulnerability
    vuln_tasks = categories.get('Vulnerability', [])
    if vuln_tasks:
        print("\n--- Vulnerability Summary ---")
        header = f"{'Task':<40s} {'ExactMatch':>10s}"
        print(header)
        print("-" * len(header))
        for task in vuln_tasks:
            m = results[task]
            print(f"{task:<40s} {m.get('exact_match',0):.4f}")


if __name__ == '__main__':
    main()
