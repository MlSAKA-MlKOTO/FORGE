"""Generate and score five seeded Prompt-MolOpt runs with FORGE."""

import argparse
import json
import os
from pathlib import Path
import pickle
import re

import pandas as pd

from .metrics import CONSTRAINTS, TASKS, clean_smiles, compute_similarity, load_test_set, success_mask

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = 'models/qwen/qwenatom+stage1_final_trainv1+stage2_clean_trainv5+stage2_sme_multiturn_train'
SYSTEM = 'You are a chemist, you should think like a human expert and answer the question'


def parse_outputs(texts, test_set):
    records = []
    for idx, (text, example) in enumerate(zip(texts, test_set.to_dict('records'))):
        source = re.findall(r'<start_smiles>(.*?)<end_smiles>', example['instruction'])
        candidates = re.findall(r'Result: <start_smiles>(.*?)<end_smiles>', text)
        sims = [compute_similarity(source[0], candidate) for candidate in candidates] if source else []
        for constraint in CONSTRAINTS:
            valid = [(smi, sim) for smi, sim in zip(candidates, sims) if sim > constraint]
            selected = valid[-1] if valid else (None, None)
            records.append(dict(sim_constraint=constraint, idx=idx, property=example['property'],
                                input_smi=source[0] if source else None,
                                output_smi=selected[0], similarity=selected[1],
                                status=('candidate_selected' if valid else
                                        'no_input' if not source else
                                        'no_output' if not candidates else 'no_candidate'),
                                input_pred=None, output_pred=None, success=False, error=None))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, default=ROOT / DEFAULT_MODEL)
    parser.add_argument('--test-set', type=Path, default=ROOT / 'sme_data/single_opt_test_originpromptmolopt.json')
    parser.add_argument('--baseline', type=Path, default=ROOT / 'repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv')
    parser.add_argument('--hyperparameter-dir', type=Path, default=ROOT / 'repos/Prompt-MolOpt/result')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'molopt_results')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(5)), choices=range(5))
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.4)
    args = parser.parse_args()
    # Resolve caller paths before setting the cwd required by legacy oracle checkpoints.
    for key in ('model_path', 'test_set', 'baseline', 'hyperparameter_dir', 'output_dir'):
        setattr(args, key, getattr(args, key).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if len(args.seeds) != len(set(args.seeds)):
        parser.error('Seeds must be unique')
    for seed in args.seeds:
        for suffix in ('.csv', '.jsonl', '.meta.json'):
            path = args.output_dir / f'{args.model_path.name}{seed}{suffix}'
            if path.exists():
                parser.error(f'Output exists; choose a new output directory: {path}')
    test_set = load_test_set(args.test_set)
    baseline = pd.read_csv(args.baseline)
    baseline['src smi'] = baseline['src smi'].map(clean_smiles)
    hyperparameters = {}
    for task in TASKS:
        with (args.hyperparameter_dir / f'hyperparameter_{task}.pkl').open('rb') as handle:
            hyperparameters[task] = pickle.load(handle)
    os.chdir(ROOT)
    os.environ.setdefault('VLLM_LOGGING_LEVEL', 'ERROR')
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers import AutoTokenizer
    from train.qwen3_mol_tokenizer import Qwen3MolTokenizer
    from smep.opt_mol_all_pred import SME_pred_for_mols

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    except (ValueError, OSError, KeyError):
        tokenizer = Qwen3MolTokenizer.from_pretrained(str(args.model_path))
    model = LLM(str(args.model_path), skip_tokenizer_init=True,
                gpu_memory_utilization=args.gpu_memory_utilization)
    prompts = []
    for example in test_set.to_dict('records'):
        text = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n'
                f'{example["instruction"]}{example["input"]}<|im_end|>\n<|im_start|>assistant\n')
        prompts.append(TokensPrompt(prompt_token_ids=tokenizer(text, add_special_tokens=False)['input_ids']))
    for seed in args.seeds:
        stem = args.output_dir / f'{args.model_path.name}{seed}'
        sampling = dict(temperature=0.3, top_p=0.95, max_tokens=1024, min_tokens=512, n=1, seed=seed)
        output = model.generate(prompts, sampling_params=SamplingParams(**sampling))
        if len(output) != len(test_set):
            raise RuntimeError('Generation count does not match test set')
        texts = [tokenizer.decode(item.outputs[0].token_ids).replace('<smi>', '') for item in output]
        # Save raw generations before oracle scoring so failures are recoverable.
        with Path(str(stem) + '.jsonl').open('x') as handle:
            for idx, text in enumerate(texts):
                handle.write(json.dumps(dict(idx=idx, text=text)) + '\n')
        with Path(str(stem) + '.meta.json').open('x') as handle:
            json.dump(dict(model_path=str(args.model_path), test_set=str(args.test_set),
                           baseline=str(args.baseline), hyperparameter_dir=str(args.hyperparameter_dir),
                           sampling=sampling, constraints=CONSTRAINTS), handle, indent=2)
        frame = parse_outputs(texts, test_set)
        for task in TASKS:
            mask = frame['property'].eq(task) & frame.status.eq('candidate_selected')
            rows = frame.loc[mask]
            if rows.empty:
                continue
            reference = baseline[baseline['task name'] == task]
            inputs = []
            for smi in rows.input_smi:
                values = reference.loc[reference['src smi'] == clean_smiles(smi), f'src pred {task}']
                if values.empty or values.isna().any() or values.nunique() != 1:
                    raise ValueError(f'Missing or inconsistent source prediction for {task}: {smi}')
                inputs.append(float(values.iloc[0]))
            hp = hyperparameters[task]
            outputs = SME_pred_for_mols(
                smis=rows.output_smi.tolist(), model_name=task, batch_size=10000,
                **{key: hp[key] for key in ('rgcn_hidden_feats', 'ffn_hidden_feats', 'lr', 'classification')})
            frame.loc[mask, 'input_pred'] = inputs
            frame.loc[mask, 'output_pred'] = outputs
            frame.loc[mask, 'success'] = success_mask(task, inputs, outputs)
        frame.to_csv(Path(str(stem) + '.csv'), index=False)
        print(f'Saved {stem}.csv')


if __name__ == '__main__':
    main()
