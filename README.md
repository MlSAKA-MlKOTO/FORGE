# FORGE: Fragment-Oriented Ranking and Generation

A two-stage framework for molecular optimization that decomposes the problem into **where to edit** (Stage 1: fragment ranking) and **how to edit** (Stage 2: fragment replacement generation). Built on Qwen3-0.6B with atom-level tokenization for stable fragment identity across molecules.

## Released Model and Data

- **Model and tokenizer**: [MlSAKA/FORGE-0.6B](https://huggingface.co/MlSAKA/FORGE-0.6B)
- **Dataset**: [MlSAKA/FORGE](https://huggingface.co/datasets/MlSAKA/FORGE)

Download the resources from the repository root:

```bash
pip install huggingface_hub
hf download MlSAKA/FORGE-0.6B --local-dir models/qwen/FORGE-0.6B
hf download MlSAKA/FORGE --repo-type dataset --local-dir sme_data
```

The data-generation sections below describe how to construct and filter the
training data from source. Downloading the released data is the starting point
for using the prepared datasets; rebuilding additionally requires the raw
ChEMBL and SME inputs listed below. Benchmark-specific fine-tuning and oracle
resources are described in the training and evaluation sections.

## Overview

![image](mainfigure.png)
FORGE reformulates molecular optimization as context-aware local editing rather than full-molecule rewriting:
- **Stage 1**: Learn to rank fragments by their context-conditioned contribution to target properties
- **Stage 2**: Learn to generate explicit fragment replacements that improve properties
- **Inference**: Adapt to black-box objectives through in-context learning with replay buffer

## Environment Setup

```bash
# Create conda environment with Python 3.10
conda create -n forge python=3.10 -y
conda activate forge

conda install -c conda-forge openbabel -y


pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Install core dependencies
pip install transformers==4.56.2
pip install rdkit==2023.9.6
pip install dgl==2.4.0+cu124 -f https://data.dgl.ai/wheels/torch-2.8/cu128/repo.html
pip install vllm==0.10.2
pip install deepspeed==0.18.8
pip install trl==0.19.0
pip install wandb==0.25.1
pip install omegaconf==2.3.0

# Install additional dependencies
pip install pandas==2.3.3 numpy==1.26.4 scipy==1.15.3 scikit-learn==1.2.2
pip install accelerate pydantic anthropic openai

pip install unimol-tools
pip install tokenizers datasets
pip install ijson PyYAML huggingface_hub
```




## Data Generation Pipeline

FORGE training data comes from three sources:
1. **SME+**: Context-conditioned fragment replacement pairs (Stage 2)
2. **ChEMBL MMPA**: Matched molecular pairs from real activity data (Stage 1 & 2)
3. **RDKit/GNN Attribution**: Fragment ranking labels (Stage 1)

### SME+ Pipeline (Context-Conditioned Fragment Pairs)

SME+ extends the original SME method by grouping fragment occurrences by their local attachment environment (ECFP radius-2) and searching for replacements within that context bin. This reduces attribution variance by 8-10% compared to context-free methods.

#### 1. Fragment Database Generation

```bash
# Generate initial fragment database from molecular decomposition
python ./smep/gen_fragdb.py
```

#### 2. Fragment Database Filtering

```bash
# Filter fragment database using interactive notebook
jupyter notebook ./smep/filterfragdb.ipynb
```

This produces a filtered fragment database with high-quality, property-relevant fragments.

#### 3. Optimization Pair Generation

```bash
# Generate optimization pairs using filtered fragment database
python ./smep/gen_opt_pairs.py
```

#### 4. Data Processing and Verification

**Generate Decomposition Data (for Stage 1 GNN attribution)**:
```bash
# Create molecular decomposition data
jupyter notebook ./make_stage1_data.ipynb
```

**Filter and Verify Optimization Pairs**:
```bash
# Filter optimization pairs by quality
jupyter notebook ./make_stage2_data.ipynb

# Verify pairs through reverse combination validation
python ./make_data/postprocess_sme_filtered.py
```

#### 5. Build Training Data

From verified optimization pairs, generate training data for both stages:

**Stage 1 ICL Data (fragment ranking with demonstrations and chembl)**:
```bash
python ./make_data/build_stage1_icl_data.py
```

**Stage 2 Optimization Data (fragment replacement pairs)**:
```bash
python ./make_data/build_stage2_sme_opt_data.py
```

**Multi-turn Trajectories (for Prompt-MolOpt benchmark)**:
```bash
python ./make_data/build_sme_multiturn_opt_data.py
```

### RDKit Attribution Pipeline (Stage 1 Ranking Labels)

Generate fragment ranking labels using RDKit's rule-based property computation:

```bash
python ./make_data/build_stage1_rdkit_fragment_attribution.py
```

This produces ranking labels for 12 RDKit properties (QED, logP, SA, TPSA, MW, HBA, HBD, rotatable bonds, aromatic rings, Fsp3, ring count, heavy atoms) by computing property deltas after fragment removal.

### ChEMBL MMPA Pipeline (Stage 1 & 2)

Extract matched molecular pairs from ChEMBL for both ranking demonstrations and verified replacement pairs:

#### 1. Extract Matched Molecular Pairs

```bash
# Perform MMPA on ChEMBL dataset
python ./make_data/extract_chembl_mmp.py
```

#### 2. Generate Training Data

**Stage 1 ICL Demonstrations**:
```bash
python ./make_data/build_stage1_icl_data.py
```

**Stage 2 Optimization Pairs**:
```bash
python ./make_data/build_stage2_chembl_opt_data.py
```

### Leakage Filtering and Release Training Data

After constructing the source pools, we apply the following filtering and
verification steps before assembling the final training sets:

1. **Freeze benchmark exclusions.** Resolve benchmark targets to ChEMBL target
   IDs using target names and component gene symbols, including related target
   entries. Collect reference molecules from PMO oracles, lead-optimization
   starting molecules, and the fixed downstream test sets configured in
   `make_data/rebuild_leakage_free.py`. Save these exclusions in a shared
   `exclusion_manifest.json` before rebuilding either stage.
2. **Filter the ChEMBL MMP pool.** Remove pairs whose target ID is excluded or
   whose source or target molecule matches an excluded structure. Structure
   matching canonicalizes the largest molecular fragment without stereochemistry,
   so stereoisomers of an excluded parent are excluded as well.
3. **Verify fragment replacements.** For Stage 2, check that the unchanged context
   plus the source/replacement fragments reconstruct the recorded source/target
   molecules. The v5 ChEMBL rebuild aligns target traversal while preserving
   target stereochemistry. SME verification assigns matching attachment labels;
   failed transitions are removed and trajectories split into contiguous valid
   segments before multi-turn examples are built.
4. **Filter the assembled examples again.** Reject an entire training example
   when any complete molecule in its instruction, answer, or in-context
   demonstrations matches the frozen structure exclusions. Apply this check to
   the final Stage 1, Stage 2, and multi-turn training sets.
5. **Audit the final outputs.** Check the retained MMP pool and final training
   examples against the exclusions, record removal counts and verification
   results, and compute SHA-256 hashes of the final training files.

This policy excludes the configured target IDs and exact parent structures;
it does not impose a scaffold split. The v5 Stage 2 rebuild reuses the frozen
v4 exclusion manifest and filtered MMP pool so all variants use the same
holdouts.

Run from the repository root after preparing the source pools described above:

```bash
# Freeze target/molecule exclusions, filter MMPs, rebuild, assemble, and verify v4.
# Requires ChEMBL 36 SQLite, target descriptions, benchmark inputs, and TDC oracles.
python make_data/rebuild_leakage_free.py manifest
python make_data/rebuild_leakage_free.py mmp
python make_data/rebuild_leakage_free.py build
python make_data/rebuild_leakage_free.py assemble
python make_data/rebuild_leakage_free.py verify

# Rebuild Stage 2 with aligned ChEMBL pairs and verified SME trajectories.
# Reuses the frozen v4 manifest and filtered MMP pool.
python make_data/rebuild_stage2_v5.py chembl
python make_data/rebuild_stage2_v5.py sme
python make_data/rebuild_stage2_v5.py assemble
```

Stage 1 uses `sme_data/leakage_free_v4/stage1_clean_train.json`. Stage 2 uses
`sme_data/leakage_free_v5/stage2_clean_train.json`, with
`stage2_sme_multiturn_clean_train.json` for Prompt-MolOpt fine-tuning;
`nofrag` and `shufflefrag` variants are ablations. Configure the training
script to select these files. The current `train/train_qwen.sh` contains
experiment-specific defaults.

Filtering uses target IDs and canonical largest-fragment structures without
stereochemistry; all complete molecules in instructions, answers, and
demonstrations are checked. This is an exact parent-structure exclusion, not
a scaffold split. Keep `exclusion_manifest.json`, filter counts,
`verification.json`, and `sha256.json` with the released dataset. The scripts
refuse to overwrite outputs; use their `--help` options when resuming phases.

### Legacy Data Aggregation

The original unfiltered aggregation commands below describe the source pipeline.
Use the clean outputs above for release experiments.


Combine all data sources into final training datasets:

```bash
# Aggregate Stage 1 data (decomposition + ranking)
python ./make_data/build_stage1_all.py

# Aggregate Stage 2 data (optimization pairs)
python ./make_data/build_stage2_final.py
```

## Model Training

### Backbone Training (Stage 1 + Stage 2)

Train the FORGE backbone on aggregated data:

```bash
cd ./train
bash train_qwen.sh
```

The backbone training includes:
- **Stage 1** (~2M samples): Fragment ranking, decomposition, vulnerability prediction, ICL ranking; using `leakage_free_v4/stage1_clean_train.json`
- **Stage 2**: SME+ trajectories (5 ADMET properties) + ChEMBL MMPs; using `leakage_free_v5/stage2_clean_train.json`


### Benchmark-Specific Fine-tuning

For specific benchmarks, continue training from the backbone:

**Prompt-MolOpt** (multi-turn trajectories):
Fine-tune on multi-turn SME+ data
using `leakage_free_v5/stage2_sme_multiturn_clean_train.json`
See train_qwen.sh for configuration


**ChemCOTBench** (extract pairs from official training set):
Extract fragment replacements from 5k training pairs
using train_chemcot_frag.json
Fine-tune in modification format without external data

**QEDDRD2** (extract pairs from official training set):
Extract fragment replacements from 272k training pairs
using train_drd_qed_frag.json
Fine-tune in modification format without external data

## Evaluation

Evaluation entry points are grouped by benchmark in `eval_*` directories.
See [eval_molopt/README.md](eval_molopt/README.md) for the reproducible
Prompt-MolOpt generation and mean/std aggregation protocol.

### 1. Prompt-MolOpt (Similarity-Constrained ADMET Optimization, need SFT)

Evaluate ESOL, BBBP, hERG, lipop, and Mutagenicity at similarity constraints
δ = 0.0, 0.4, and 0.6. Run from the repository root with a checkpoint fine-tuned
on the multi-turn data described above. In the example below,
`models/qwen/FORGE-MolOpt` is the local path to that fine-tuned checkpoint;
replace it with your checkpoint path. The released backbone is downloaded to
`models/qwen/FORGE-0.6B` by the command above.

Clone the upstream Prompt-MolOpt repository from the repository root:

```bash
git clone https://github.com/wzxxxx/Prompt-MolOpt.git repos/Prompt-MolOpt
```

`repos/` is kept as a dependency directory; its subdirectories are ignored by
Git. Follow the upstream setup instructions for any required oracle weights
and result assets.

The evaluator also requires the original Prompt-MolOpt assets under
`repos/Prompt-MolOpt/`: the SME oracle checkpoints in `checkpoints/sme/`,
`result/hyperparameter_{TASK}.pkl`, and
`result/Prompt_MolOpt_ADMET_result_all_pred.csv`.
The default test set is
`sme_data/single_opt_test_originpromptmolopt.json` (10,485 examples in the
current experiment). Use the same `--test-set` for generation and aggregation
when evaluating another test set.

```bash
# Generate and score seeds 0–4; save one CSV per seed plus raw generations.
CUDA_VISIBLE_DEVICES=0 python -m eval_molopt.run \
  --model-path models/qwen/FORGE-MolOpt \
  --test-set sme_data/single_opt_test_originpromptmolopt.json

# Aggregate the saved runs and the Prompt-MolOpt baseline; no LLM loading.
python -m eval_molopt.summarize \
  --results molopt_results/FORGE-MolOpt[0-4].csv \
  --test-set sme_data/single_opt_test_originpromptmolopt.json \
  --baseline repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv
```

Results are saved to `molopt_results/summary/per_run.csv` and `mean_std.csv`.
Success rates use all test examples for each task as the denominator, including
failed generations. Standard deviation defaults to sample std (`ddof=1`);
`--ddof 0` selects population std. FORGE mean/std is computed across generation
seeds. The baseline's five output columns are beam-search candidate ranks, so
its mean/std is computed across candidate columns, not independent seed runs;
the `unit` field distinguishes these in the output.

The root `python eval_molopt.py` entry point remains supported. See
[the MolOpt evaluation guide](eval_molopt/README.md) for success criteria,
threshold conventions, and all command options.

### 2. PMO-1K (Black-Box Oracle Optimization, OOD)

Test sample-efficient adaptation to 22 unnamed black-box objectives with 1000 oracle calls:

```bash
cd ./eval_pmo
python reinvent_optimize.py
```

### 3. QED-DRD2 (Multi-Objective Optimization, need SFT)

Compare explicit fragment modification vs. end-to-end SMILES generation:

```bash
jupyter notebook test_qeddrd.ipynb
```

### 4. Lead Optimization (Real-Target Optimization, OOD)

Test on real drug discovery targets:

```bash
cd ./eval_lead
bash icl.sh
```

### 5. ChemCOTBench (Comparison with Larger Models, need SFT)

Test our model against 8B text-only models and latent-reasoning baselines on 6 tasks:

```bash
cd ./eval_chemcotbench
jupyter notebook run.ipynb
```

### 6. MOLLEO Prompt Robustness Test

Test model's insensitivity to prompt variations:

```bash
cd ./MOLLEO/single_objective
bash run.sh
```

### 7. Fragment Decoupling Analysis

Quantify context-dependence of fragment attributions:

```bash
cd ./fragment_decoupling_analysis

# Step 1: Fine-tune attribution models
# Uni-Mol
python -c "from run_unimol_experiment import finetune, DATASETS; \
    [finetune(n, epochs=10) for n in DATASETS]"

# ChemBERTa
python -c "from test_chemberta import train_chemberta, DATASETS; \
    [train_chemberta(n, t, f'data/{n}.csv', epochs=20) for n, (t, _) in DATASETS.items()]"

# Step 2: Cache attributions
python run_unimol_topk_sweep.py
python run_chemberta_topk_sweep.py

# Step 3: Run decoupling sweeps
python run_topk_findenv.py      # Top-k fragment analysis
python run_radius_sweep.py      # ECFP radius parameter sweep
python run_shared_shuffle.py    # Shared fragment shuffle test
```

## Directory Structure

```
SME/
├── smep/                              # SME+ context-conditioned pipeline
│   ├── gen_fragdb.py                 # Generate fragment database
│   ├── filterfragdb.ipynb            # Filter high-quality fragments
│   └── gen_opt_pairs.py              # Generate context-conditioned pairs
├── make_data/                         # Data construction scripts
│   ├── rebuild_leakage_free.py      # Frozen holdouts, filtering, audit
│   ├── rebuild_stage2_v5.py         # Aligned and filtered Stage 2 rebuild
│   ├── extract_chembl_mmp.py         # ChEMBL matched molecular pairs
│   ├── build_stage1_rdkit_fragment_attribution.py  # RDKit ranking labels
│   ├── build_stage1_icl_data.py      # Stage 1 ICL demonstrations
│   ├── build_stage2_sme_opt_data.py  # Stage 2 SME+ pairs
│   ├── build_stage2_chembl_opt_data.py  # Stage 2 ChEMBL pairs
│   ├── build_sme_multiturn_opt_data.py  # Multi-turn trajectories
│   ├── postprocess_sme_filtered.py   # Verify optimization pairs
│   ├── build_stage1_all.py           # Aggregate Stage 1 data
│   └── build_stage2_final.py         # Aggregate Stage 2 data
├── make_stage1_data.ipynb            # Generate decomposition data
├── make_stage2_data.ipynb            # Filter optimization pairs
├── train/
│   ├── train_qwen.sh                 # Training script
│   ├── train_qwen.py                 # Qwen training code
│   ├── tokenizer.py                  # atom-level tokenizer
│   ├── science_tokens.txt            # Extended vocabulary
│   └── ds_config.json                # DeepSpeed ZeRO-1 config
├── eval_molopt/                       # Prompt-MolOpt generation and mean/std
│   ├── run.py
│   ├── metrics.py
│   └── summarize.py
├── eval_molopt.py                    # Compatibility entry point
├── eval_pmo/                          # PMO-1K benchmark
│   └── reinvent_optimize.py
├── eval_lead/                         # Lead optimization
│   └── icl.sh
├── eval_chemcotbench/                # ChemCOTBench evaluation
│   └── run.ipynb
├── fragment_decoupling_analysis/     # Context-dependence analysis
│   ├── run_unimol_experiment.py
│   ├── test_chemberta.py
│   ├── run_topk_findenv.py
│   ├── run_radius_sweep.py
│   └── run_shared_shuffle.py
├── MOLLEO/                            # Prompt robustness tests
│   └── single_objective/run.sh
├── test_qeddrd.ipynb                 # QED-DRD2 evaluation notebook
├── repos/                            # External repositories (subdirectories ignored)
├── sme_data/                         # Training data
└── models/                           # Saved checkpoints
    ├── qwen/                         # FORGE backbone models
    └── lactica/                      # Legacy ChemLactica models
```

