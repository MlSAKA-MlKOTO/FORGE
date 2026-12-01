# Prompt-MolOpt evaluation

The released backbone and tokenizer are available at
[MlSAKA/FORGE-0.6B](https://huggingface.co/MlSAKA/FORGE-0.6B), and the dataset at
[MlSAKA/FORGE](https://huggingface.co/datasets/MlSAKA/FORGE). See the root
[README](../README.md#released-model-and-data) for download commands and
[filtering protocol](../README.md#leakage-filtering-and-release-training-data).
Use a checkpoint fine-tuned on the multi-turn training data for this benchmark;
`models/qwen/FORGE-MolOpt` below denotes its local path.

Run commands from the repository root. Generation requires the training/vLLM
and SME oracle environment, the FORGE checkpoint, and the original
`repos/Prompt-MolOpt/{result,checkpoints/sme}` assets. Aggregating FORGE CSVs
requires only NumPy/pandas; aggregating the baseline also requires RDKit.

Clone the upstream dependency from the repository root and follow its setup
instructions for the oracle checkpoints and result assets:

```bash
git clone https://github.com/wzxxxx/Prompt-MolOpt.git repos/Prompt-MolOpt
```

```bash
# Five independent generation seeds (0..4); CUDA_VISIBLE_DEVICES selects the GPU.
CUDA_VISIBLE_DEVICES=0 python -m eval_molopt.run --model-path models/qwen/FORGE-MolOpt

# A single model's runs. Quote nothing around the glob so the shell expands it.
python -m eval_molopt.summarize \
  --results molopt_results/FORGE-MolOpt[0-4].csv \
  --baseline repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv

# Baseline alone
python -m eval_molopt.summarize \
  --baseline repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv
```

The root `python eval_molopt.py` command remains a compatibility entry point.
Use `--help` for paths and seeds. Existing output files are never overwritten by
generation. Raw generations (`.jsonl`) and settings (`.meta.json`) are saved
before oracle scoring. Checkpoint loading in the legacy SME oracle uses paths
relative to the repository root; the runner sets that working directory.

The default test set is `sme_data/single_opt_test_originpromptmolopt.json`
(10,485 rows in the current experiment), matching the existing result CSVs.
For other test sets pass the matching `--test-set` to both commands. Both the
`property` string and single-key `properties` dictionary formats are supported.
The summarizer verifies sample indices, task labels, and input SMILES (after
notebook isotope normalization). It cannot verify which model produced legacy
CSVs; filenames should preserve the checkpoint name and final seed digit.

## Metric definition

Each task's success rate is `n_success / n_total_test_samples_for_task`.
Missing candidates, invalid generations, and parsing failures count as failures,
including rows omitted by the old runner. Classification denominators include
all task inputs, following the final `num_succeed / len(task_test_set)` output
in `test_molopt.ipynb`, rather than the older validity-adjusted calculation.

| Task | Success criterion |
| --- | --- |
| ESOL, lipop | output prediction − input prediction ≥ 0.5 |
| hERG, Mutagenicity | input ≥ 0.5 and output < 0.5 |
| BBBP | input ≤ 0.5 and output > 0.5 |

Similarity is Tanimoto of radius-2, 2048-bit Morgan fingerprints. Constraints
are 0.0, 0.4, and 0.6. FORGE selects the **last** generated `Result:` candidate
with similarity **>** the constraint, as in the original evaluator. The baseline
preserves its notebook rule, similarity **≥** the constraint, and treats `CC`
as a failed-output sentinel. Baseline rows match each single task name exactly;
multi-task rows are excluded. Each `opt smi 1` … `opt smi 5` column is one candidate rank from beam search
(`n_best=5`), not an independent seed run. Baseline mean/std describes variation
across these five candidate columns; FORGE mean/std describes variation across
generation seeds. The output `unit` column makes this distinction explicit.

Outputs under `molopt_results/summary/`:

- `per_run.csv`: per-seed or per-candidate-column successes, denominators, and rates.
- `mean_std.csv`: mean and standard deviation across values for each model/task/constraint.

CSV rates are fractions; printed rates are percentages. Standard deviation is
sample std (`ddof=1`); use `--ddof 0` for population std. A single run gives
`n_values=1` and undefined sample std (`NaN`). Different model filename prefixes
are grouped separately, so incomplete experiments are visible.

```bash
python -m unittest eval_molopt.test_metrics -v
```
