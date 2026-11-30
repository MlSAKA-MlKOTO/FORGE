# Fragment Decoupling Analysis — Reproduction Guide

End-to-end pipeline for the ICML 2026 paper's fragment-decoupling experiments:
top-$K$ frequent-fragment sweep, within-fragment shuffled-attribution null,
ECFP-radius sweep, and cross-model (Uni-Mol vs ChemBERTa) decomposition.

All paths below are relative to `SME/fragment_decoupling_analysis/`.


## 1. Inputs

- **Molecule pool**: `SME/sme_data/preprocess/*.pkl` — preprocessed SME records
  (`smiles_l, sub_smi_l, smask_idx_l, env_l, ...`). The sweep loads the first 10
  pkl files and caps at 10K molecules. ~130K (molecule, fragment) records.
- **Property datasets**: `data/{BACE,BBBP,ClinTox,ESOL,FreeSolv,Lipophilicity}.csv`
- **Trained models**:
  - `models/{prop}/config.yaml` — Uni-Mol checkpoints (created in step 2a)
  - ChemBERTa per-property heads at `MODEL_DIR` referenced in `test_chemberta.py`
- **SME (RGCN) baseline VRs**: `results/sme_all_decoupling.csv` (precomputed, 150 rows
  = top-30 fragments × 5 properties).

## 2. One-time setup

### 2a. Fine-tune models on the MoleculeNet datasets

**Uni-Mol** (in `unimol_test` env):

```python
from run_unimol_experiment import finetune, DATASETS
for name in DATASETS:
    finetune(name, epochs=10)
```

Each run dumps to `models/{name}/`. Skip if `config.yaml` already exists.

**ChemBERTa** (in `sme` env):

```python
from test_chemberta import train_chemberta, DATASETS
for name, (task, _) in DATASETS.items():
    data_path = f'data/{name}.csv'
    train_chemberta(name, task, data_path, epochs=20)
```

Each run dumps to `models_chemberta/{name}/model.pt`. Skip if already exists.

### 2b. Generate cached attribution CSVs

This is the slow step (Uni-Mol/ChemBERTa inference over ~126K SMILES per
property). It writes `results/{model}_{prop}_attributions_topk.csv` files
that **every downstream script reuses**.

```bash
# Uni-Mol: needs unimol_test env, has the inference pipeline inside
/home/qingczhang/.conda/envs/unimol_test/bin/python run_unimol_topk_sweep.py

# ChemBERTa: sme env is fine
/home/qingczhang/.conda/envs/sme/bin/python run_chemberta_topk_sweep.py
```

Cache outputs (12 files, ~50–80 MB each):
- `results/{unimol,chemberta}_{BACE,BBBP,ClinTox,ESOL,FreeSolv,Lipophilicity}_attributions_topk.csv`

Each row = one (full_smi, sub_smi, env, attri_mean) attribution event.
**`env` here is whatever the SME pkl provided (radius=2 by default).** Steps
below override it on-the-fly using `compare_ecfp_radius.find_env`.

## 3. Main experiments

All scripts below run in `sme` env and consume the cached CSVs from step 2b
plus the SME `preprocess/*.pkl` files. None of them re-run model inference.

### 3a. Top-K sweep + shuffled-null with unified env extraction

`run_topk_findenv.py` is the **canonical** sweep used in the paper's table.
It recomputes envs with `find_env(mol, mask, radius=2)` so numbers match the
radius-sweep table exactly.

```bash
/home/qingczhang/.conda/envs/sme/bin/python run_topk_findenv.py
```

Output: `results/topk_shuffle_null_both_findenv.csv` (5100 rows: 2 models ×
3 K × ~850 cells).

Console prints feed three paper tables in `paperwork/icml2026/tab_vr_topk.tex`:
- Headline real / shuffled / Δ per (model, K)
- Cross-model Pearson decomposition (raw / shuffled / Δ)
- Per-property Δ at K=300

### 3b. ECFP-radius sweep

```bash
/home/qingczhang/.conda/envs/sme/bin/python run_radius_sweep.py
```

K=100 fixed, radius ∈ {1,2,3,4}, ChemBERTa attributions only. Output:
`results/ecfp_radius_topk_shuffle.csv` (2274 rows). Feeds
`paperwork/icml2026/tab_vr_radius.tex`.

### 3c. Shared-permutation cross-model check (sanity test)

Verifies that independent shuffles do not artificially deflate r(Δ_u, Δ_c).
Uses the same permutation indices for Uni-Mol and ChemBERTa within each cell.

```bash
/home/qingczhang/.conda/envs/sme/bin/python run_shared_shuffle.py
```

Output: `results/shared_shuffle_both.csv` (2544 rows). Confirms r(Δ) is
unchanged within ±0.015 vs independent shuffles → conclusion that the
high cross-model agreement on raw VR is a binning artifact stands.

## 4. Figures

### 4a. Three-model boxplot (`fig_topk_boxplot.pdf`)

```bash
/home/qingczhang/.conda/envs/sme/bin/python plot_topk_boxplot.py
```

Reads `results/topk_shuffle_null_both_findenv.csv` + `results/sme_all_decoupling.csv`.
`K_LIST` at the top of the script controls which panels are drawn.

### 4b. Per-fragment strip plot (`fig_fragment_strip.pdf`)

```bash
/home/qingczhang/.conda/envs/sme/bin/python plot_fragment_strip.py
```

One row per top-30 fragment, dots = per-molecule attribution, colored by
top-N ECFP envs (rest gray). Rows ordered by VR. Edit constants at top of
script to switch model / property:

```python
MODEL_PREFIX = 'chemberta'    # 'unimol' | 'chemberta'
MODEL_LABEL  = 'ChemBERTa'
PROPERTY     = 'ESOL'
```

## 5. End-to-end from scratch

```bash
cd SME/fragment_decoupling_analysis

# Step 2a: fine-tune models (long; once)
# Uni-Mol
python -c \
    "from run_unimol_experiment import finetune, DATASETS;
     [finetune(n, epochs=10) for n in DATASETS]"

# ChemBERTa
python -c \
    "from test_chemberta import train_chemberta, DATASETS;
     [train_chemberta(n, t, f'data/{n}.csv', epochs=20) for n, (t, _) in DATASETS.items()]"

# Step 2b: cache attributions
python run_unimol_topk_sweep.py
python run_chemberta_topk_sweep.py

# Step 3: sweeps (fast; uses cached attributions)
python run_topk_findenv.py 
python run_radius_sweep.py # radius test
python run_shared_shuffle.py

# Step 4: figures
python plot_topk_boxplot.py
python plot_fragment_strip.py
```

## 6. Key knobs

In `run_topk_findenv.py` / `run_radius_sweep.py`:
- `NUM_FILES = 10`, `MAX_MOL = 10000` — molecule pool size (10 pkls ≈ 40K
  raw mols; first 10K are kept)
- `K_LIST = [30, 100, 300]` — top-frequency cutoffs
- `N_SHUFFLE = 20` — permutations per cell for the within-fragment null
- `SEED = 0`
- `RADIUS = 2` (only in `run_topk_findenv.py`; `run_radius_sweep.py` sweeps 1–4)

Cell filter: `sub_connect_num <= 2` (at most two attachment markers),
at least 5 attribution occurrences per fragment, and at least 2 environment
groups with at least 2 occurrences each. The `n_mol` output column counts
occurrences (rows), not necessarily distinct host molecules.

## 7. Definitions

- **`attri_mean`** = `pred(full) − pred(masked)` for one (mol, fragment) pair.
- **`env`** = ECFP-style SMARTS of the atoms within `radius` hops outside
  the masked fragment (see `compare_ecfp_radius.find_env`).
- **VR (standard-deviation reduction)** for a (property, fragment) cell in
  the canonical `run_topk_findenv.py` and `run_radius_sweep.py`:
  let $N$ be the number of all eligible occurrences, $I_e$ the occurrences in
  environment $e$, $n_e=|I_e|$, and $\mathcal E_2=\{e:n_e\ge2\}$. Then
  $$s_e=\sqrt{\frac1{n_e}\sum_{i\in I_e}(a_i-\bar a_e)^2},\qquad
    s_{\rm all}=\sqrt{\frac1N\sum_{i=1}^N(a_i-\bar a)^2},$$
  $$s_{\rm grouped}=\frac{\sum_{e\in\mathcal E_2}n_e s_e}
                              {\sum_{e\in\mathcal E_2}n_e},\qquad
    \mathrm{VR}=100\left(1-\frac{s_{\rm grouped}}{s_{\rm all}}\right)\%.$$
  This is a size-weighted arithmetic mean of within-group SDs, **not** the
  classical pooled SD (square root of a pooled variance). Both SDs use
  `ddof=0`. Singleton groups are omitted only from the grouped numerator
  and its weight normalization; they remain in $s_{\rm all}$. Groups of
  size 2 or 3 are retained with no shrinkage. Cells with $N<5$, fewer than
  two non-singleton groups, or zero overall SD are excluded. Legacy scripts
  may use different `ddof` conventions; do not mix their outputs with the
  canonical results.
- **Shuffled-null VR**: same formula but `attri_mean` permuted within the
  fragment/property/model's rows (including singleton rows), averaged over
  20 independent permutation draws, using NumPy `default_rng(0)` separately
  for each model. Environment labels stay fixed: every bin size, singleton
  membership position, and group eligibility rule is preserved exactly.
- **Δ** = real VR − mean shuffled VR, in percentage points. Headline values
  are unweighted means over eligible (property, fragment) cells at each K.
  This is excess in-sample SD reduction relative to the matched partition
  null, not a causal effect or an out-of-sample variance-explained statistic.

### Recover variability for the reviewer

```bash
/home/qingczhang/.conda/envs/sme/bin/python fragment_decoupling_analysis/audit_vr_shuffle_variability.py
```

Run from the repository root (the script also accepts other working directories).
This reuses cached attributions, recomputes radius-2 environments, checks row
identity, and reproduces all canonical real/null cell means to `atol=1e-9`.
It writes per-draw values and summaries under `results/reviewer_vr_audit/`.
The aggregate shuffle SD is the sample SD of the 20 cell-averaged gaps;
the Monte Carlo SE of the mean is that SD divided by $\sqrt{20}$.
Neither quantity measures uncertainty from sampling a new molecule pool.

## 8. Output files reference

| File | Source | Used by |
|------|--------|---------|
| `results/{model}_{prop}_attributions_topk.csv` | step 2b | every sweep |
| `results/topk_shuffle_null_both_findenv.csv`  | `run_topk_findenv.py` | tab_vr_topk, boxplot |
| `results/ecfp_radius_topk_shuffle.csv`         | `run_radius_sweep.py` | tab_vr_radius |
| `results/shared_shuffle_both.csv`              | `run_shared_shuffle.py` | sanity check |
| `results/sme_all_decoupling.csv`               | (precomputed upstream) | boxplot |
| `paperwork/icml2026/tab_vr_topk.tex`           | manual from console | paper |
| `paperwork/icml2026/tab_vr_radius.tex`         | manual from console | paper |
| `paperwork/icml2026/fig_topk_boxplot.pdf`      | `plot_topk_boxplot.py` | paper |
| `paperwork/icml2026/fig_fragment_strip.pdf`    | `plot_fragment_strip.py` | paper |

## 9. Deprecated scripts

These still exist but are superseded; do not use for new results.

- `run_shuffle_null.py` (Uni-Mol only, original pkl env) — superseded by `run_topk_findenv.py`
- `run_shuffle_null_both.py` (uses pkl env, mismatched with radius sweep at r=2)
- `compare_ecfp_radius.py` (small 500-mol version) — superseded by `run_radius_sweep.py`,
  but its `find_env` is still imported elsewhere
- `build_motivation_ab.py` / `build_motivation_abc.py` / `build_three_model_comparison.py`
  — older figure builders; the new canonical figures are `plot_topk_boxplot.py` and
  `plot_fragment_strip.py`
