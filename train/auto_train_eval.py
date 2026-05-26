"""
Per-task MoleculeNet fine-tuning + best-checkpoint eval pipeline (biot5-style).

For each task:
  1. Fine-tune on the task's train split, saving checkpoints every epoch.
  2. Evaluate every checkpoint on the valid split.
  3. Pick the best checkpoint by the task's primary metric.
  4. Evaluate the best checkpoint on the test split.
  5. Write a per-task summary + an aggregate summary.

Usage:
    # Single tasks
    python auto_train_eval.py --tasks bbbp bace --gpu 0

    # A whole group
    python auto_train_eval.py --group sider --gpu 0
    python auto_train_eval.py --group tox21 --gpu 1
    python auto_train_eval.py --group cls_simple --gpu 2

    # Full override
    python auto_train_eval.py --tasks sider_cardiac_disorders \\
        --gpu 0 --num_train_epochs 20 --lr 2e-5 --per_device_train_batch_size 4
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SME_ROOT = Path('../')
TRAIN_DIR = SME_ROOT / 'train'
PRED_DIR = SME_ROOT / 'property_prediction'
DATA_DIR = SME_ROOT / 'sme_data' / 'property_prediction'

REGRESSION_TASKS = {'esol', 'freesolv', 'lipo'}
LOWER_IS_BETTER = {'rmse', 'mae'}

# Group names that are prefixes (not themselves a task). If a user passes
# "sider" as a task stem we auto-expand to all sider subtasks.
GROUP_PREFIXES = {'sider', 'tox21', 'clintox'}


def discover_group(group: str) -> list[str]:
    """Expand a group name to a list of task stems by scanning train files."""
    stems = []
    if group in GROUP_PREFIXES:
        prefix = f'molnet_{group}_'
        for f in sorted(DATA_DIR.glob(f'{prefix}*_train_frag.json')):
            stem = f.stem[len('molnet_'):-len('_train_frag')]
            stems.append(stem)
    elif group == 'cls_simple':
        stems = ['bbbp', 'bace', 'hiv', 'clintox_ct_tox', 'clintox_fda_approved']
    elif group == 'regression':
        stems = ['esol', 'freesolv', 'lipo']
    elif group == 'all':
        for f in sorted(DATA_DIR.glob('molnet_*_train_frag.json')):
            stems.append(f.stem[len('molnet_'):-len('_train_frag')])
    else:
        raise ValueError(f'Unknown group: {group}')
    return stems


def expand_tasks(raw_tasks: list[str]) -> list[str]:
    """If a raw task stem is actually a group prefix, expand it. Dedup, preserve order."""
    out = []
    seen = set()
    for t in raw_tasks:
        candidates = discover_group(t) if t in GROUP_PREFIXES or t in ('cls_simple', 'regression', 'all') else [t]
        for c in candidates:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def task_metric(task_stem: str) -> tuple[str, bool]:
    """Return (primary_metric, higher_is_better) for a task."""
    base = task_stem.split('_')[0]
    if base in REGRESSION_TASKS:
        return 'rmse', False
    return 'auroc', True


def list_checkpoints(output_dir: Path) -> list[Path]:
    """All `checkpoint-*` subdirectories, sorted by step number."""
    ckpts = []
    for p in output_dir.glob('checkpoint-*'):
        if not p.is_dir():
            continue
        m = re.match(r'checkpoint-(\d+)', p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    ckpts.sort()
    return [p for _, p in ckpts]


def run(cmd: list[str], env: dict | None = None, cwd: Path | None = None):
    """Run a subprocess, streaming stdout/stderr; raise on failure."""
    print('\n$ ' + ' '.join(str(c) for c in cmd))
    proc = subprocess.run(cmd, env=env, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed (rc={proc.returncode}): {cmd[0]}')


def run_training(task_stem: str, args, task_out: Path) -> None:
    """Fine-tune on a single task. Saves checkpoints every epoch to task_out."""
    if (task_out / 'trainer_state.json').exists() and not args.force_retrain:
        print(f'  [skip training] {task_out} already has a trainer_state.json')
        return
    task_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        # sys.executable, str(TRAIN_DIR / 'train_molnet.py'),
        # '--model_path', args.base_model,
        # '--train_files', f'molnet_{task_stem}_train_{args.variant}.json',
        # '--data_dir', str(DATA_DIR),
        # '--output_dir', str(task_out),
        # '--num_train_epochs', str(args.num_train_epochs),
        # '--per_device_train_batch_size', str(args.per_device_train_batch_size),
        # '--gradient_accumulation_steps', str(args.gradient_accumulation_steps),
        # '--learning_rate', str(args.lr),
        # '--save_strategy', 'epoch',
        # '--save_total_limit', str(args.save_total_limit),
        # '--logging_steps', '20',
        # '--report_to', 'none',
        sys.executable, str(TRAIN_DIR / 'train_qwen.py'),
        '--model_path', args.base_model,
        '--data_path', str(DATA_DIR / f'molnet_{task_stem}_train_{args.variant}{args.icl}.json'),
        '--output_dir', str(task_out),
        '--num_train_epochs', str(args.num_train_epochs),
        '--per_device_train_batch_size', str(args.per_device_train_batch_size),
        '--gradient_accumulation_steps', str(args.gradient_accumulation_steps),
        '--learning_rate', str(args.lr),
        '--save_strategy', 'steps',
        '--save_steps', '0.2',
        '--save_total_limit', str(args.save_total_limit),
        '--logging_steps', '20',
        '--report_to', 'none',
    ]
    if args.wandb:
        cmd += ['--wandb_name', f'auto_{task_stem}']
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    run(cmd, env=env, cwd=TRAIN_DIR)


def run_eval(model_path: Path, eval_file: str, output_dir: Path, args) -> dict:
    """Run eval_property_prediction.py on a single eval file, return metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f'{Path(eval_file).stem}_metrics.json'
    if metrics_path.exists() and not args.force_eval:
        return json.loads(metrics_path.read_text())

    cmd = [
        sys.executable, str(PRED_DIR / 'eval_property_prediction_qwen.py'),
        '--model_path', str(model_path),
        '--eval_files', eval_file,
        '--output_dir', str(output_dir),
        '--batch_size', str(args.eval_batch_size),
    ]
    if args.use_vllm:
        cmd += ['--use_vllm', '--max_model_len', str(args.max_model_len)]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    run(cmd, env=env, cwd=PRED_DIR)

    if not metrics_path.exists():
        raise FileNotFoundError(f'Expected metrics at {metrics_path} but got none')
    return json.loads(metrics_path.read_text())


def pick_best(ckpt_metrics: list[tuple[Path, dict]], metric: str,
              higher_is_better: bool) -> tuple[Path, dict]:
    def key(item):
        m = item[1].get(metric)
        if m is None or (isinstance(m, float) and m != m):  # None or NaN
            return float('-inf') if higher_is_better else float('inf')
        return m if higher_is_better else -m
    return max(ckpt_metrics, key=key)


def process_task(task_stem: str, args) -> dict:
    print(f'\n{"="*80}\nTASK: {task_stem}\n{"="*80}')
    metric, higher_is_better = task_metric(task_stem)
    print(f'  primary metric: {metric} ({"higher" if higher_is_better else "lower"} is better)')

    task_out = Path(args.base_output) / task_stem
    valid_file = f'molnet_{task_stem}_valid_{args.variant}{args.icl}.json'
    test_file = f'molnet_{task_stem}_test_{args.variant}{args.icl}.json'
    for f in (valid_file, test_file):
        if not (DATA_DIR / f).exists():
            raise FileNotFoundError(f'Missing eval file: {DATA_DIR / f}')

    # 1. Train
    run_training(task_stem, args, task_out)

    # 2. Eval all checkpoints on valid
    ckpts = list_checkpoints(task_out)
    if not ckpts:
        raise RuntimeError(f'No checkpoint-* directories found under {task_out}')
    print(f'  {len(ckpts)} checkpoints found')

    valid_results = []
    for ckpt in ckpts:
        valid_out = ckpt / 'valid_eval'
        print(f'\n  -- valid eval: {ckpt.name} --')
        m = run_eval(ckpt, valid_file, valid_out, args)
        valid_results.append((ckpt, m))
        print(f'    {metric}={m.get(metric)}  parse_rate={m.get("parse_rate")}')

    # 3. Pick best
    best_ckpt, best_metrics = pick_best(valid_results, metric, higher_is_better)
    print(f'\n  BEST on valid: {best_ckpt.name}  {metric}={best_metrics.get(metric)}')

    # 4. Test eval with best
    test_out = Path(args.base_output) / task_stem / 'test_eval_best'
    print(f'\n  -- test eval: {best_ckpt.name} --')
    test_metrics = run_eval(best_ckpt, test_file, test_out, args)
    print(f'    test {metric}={test_metrics.get(metric)}  parse_rate={test_metrics.get("parse_rate")}')

    summary = {
        'task': task_stem,
        'primary_metric': metric,
        'best_ckpt': best_ckpt.name,
        'best_ckpt_path': str(best_ckpt),
        'valid_metric': best_metrics.get(metric),
        'valid_metrics': best_metrics,
        'test_metric': test_metrics.get(metric),
        'test_metrics': test_metrics,
        'valid_all': [{'ckpt': c.name, metric: m.get(metric)} for c, m in valid_results],
    }
    (task_out / 'auto_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def print_aggregate(summaries: list[dict]):
    print(f'\n{"="*80}\nAGGREGATE SUMMARY\n{"="*80}')
    hdr = f'{"task":<55} {"metric":<6} {"best_ckpt":<18} {"valid":>10} {"test":>10}'
    print(hdr)
    print('-' * len(hdr))
    for s in summaries:
        v = s['valid_metric']
        t = s['test_metric']
        v_str = f'{v:.4f}' if isinstance(v, (int, float)) else 'nan'
        t_str = f'{t:.4f}' if isinstance(t, (int, float)) else 'nan'
        print(f'{s["task"]:<55} {s["primary_metric"]:<6} {s["best_ckpt"]:<18} {v_str:>10} {t_str:>10}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tasks', nargs='+', default=None,
                   help='Task stems or group names (bbbp, sider_cardiac_disorders, sider, tox21, ...)')
    p.add_argument('--group', default=None,
                   choices=['sider', 'tox21', 'clintox', 'cls_simple', 'regression', 'all'],
                   help='Expand a group of tasks (same effect as passing the name to --tasks)')
    p.add_argument('--variant', default='frag', choices=['frag', 'nofrag'],
                   help='Which data variant to use (maps to *_{train,valid,test}_{variant}.json)')
    p.add_argument('--icl', default='_icl')
    p.add_argument('--base_model', default='../models/qwen/qwenatom+stage1_final_train')#+stage1_final_train
    # p.add_argument('--base_model', default='../models/molxpt')
    p.add_argument('--base_output', default='../models/qwen/stage1_final_train_molnet_auto_frag_icl',
    # p.add_argument('--base_output', default='../models/molxpt/molnet_auto',
                   help='Root output dir; each task gets its own subdir')
    p.add_argument('--summary_out', default=None,
                   help='Where to write aggregate summary JSON (default: base_output/summary.json)')
    p.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES for all subprocesses')
    # Training
    p.add_argument('--num_train_epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--per_device_train_batch_size', type=int, default=1)
    p.add_argument('--gradient_accumulation_steps', type=int, default=2)
    p.add_argument('--save_total_limit', type=int, default=10)
    p.add_argument('--force_retrain', action='store_true',
                   help='Retrain even if task_out already has checkpoints')
    p.add_argument('--wandb', action='store_true')
    # Eval
    p.add_argument('--use_vllm', action='store_true',
                   help='Use vLLM for eval (faster on large eval sets, slower load-per-ckpt)')
    p.add_argument('--eval_batch_size', type=int, default=8)
    p.add_argument('--max_model_len', type=int, default=4096)
    p.add_argument('--force_eval', action='store_true',
                   help='Recompute eval even if metrics JSON already exists')

    args = p.parse_args()
    if not args.tasks and not args.group:
        p.error('Specify --tasks ... or --group ...')
    raw = list(args.tasks or [])
    if args.group:
        raw.append(args.group)
    args.tasks = expand_tasks(raw)
    if not args.tasks:
        p.error('No tasks after expansion')
    return args


def main():
    args = parse_args()
    Path(args.base_output).mkdir(parents=True, exist_ok=True)

    print(f'Running {len(args.tasks)} tasks on GPU {args.gpu}')
    for t in args.tasks:
        print(f'  - {t}')

    summaries = []
    failures = []
    for t in args.tasks:
        try:
            summaries.append(process_task(t, args))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'\n!!! FAILED: {t}: {e}\n')
            failures.append((t, str(e)))

    print_aggregate(summaries)

    out = Path(args.summary_out or (Path(args.base_output) / 'summary.json'))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summaries': summaries, 'failures': failures}, indent=2))
    print(f'\nAggregate summary: {out}')
    if failures:
        print(f'\nFailures ({len(failures)}):')
        for t, e in failures:
            print(f'  {t}: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
