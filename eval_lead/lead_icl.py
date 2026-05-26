"""ICL-based lead optimization for the genmol lead task.

Adapts the ICL prompt paradigm from
  repos/ChemLactica/chemlactica/mol_opt/rft_optimize.py
(which itself reuses prompts from reinvent_optimize.py) to the genmol
lead-optimization setting:
  - oracle = DockingVina (qvina02) -> DS, plus QED / SA / similarity-to-start
  - lead-opt criteria: DS > start_DS, QED >= 0.6, SA >= 6/9, sim >= sim_thr
  - generated molecules are filtered by these criteria before being recorded
    as ICL pairs

No model training (no RFT, no REINVENT loss). Pure generate -> score ->
update pool -> rebuild ICL demos.

Result CSV format matches scripts/exps/lead/run.py exactly so eval.py works.

Usage:
    python lead_icl.py \
        --config_default lead_icl_hparams.yaml \
        --output_dir results
"""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
from time import time

import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, QED, RDConfig
from transformers import AutoModelForCausalLM

# repo paths -----------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.realpath('.'))


sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))

import sascorer  # noqa: E402

from ..eval_pmo.reinvent_optimize import (  # noqa: E402
    MolPool,
    format_direct_prompt,
    format_prompt,
    parse_modification,
    parse_result_smiles,
    set_seed,
)
from ..train.qwen3_mol_tokenizer import Qwen3MolTokenizer  # noqa: E402

from docking.docking import DockingVina  # noqa: E402

RDLogger.DisableLog("rdApp.*")


# ── Lead oracle: DS, QED, SA, sim ───────────────────────────────────────────


class LeadOracle:
    """Wraps DockingVina + QED + SA + Tanimoto-sim against a start molecule.

    The "score" used for pool/pair-history ranking is a multiplicative
    composite over all four objectives, mirroring genmol's TOTAL column
    (which uses DS_norm * QED * SA_norm) and additionally folding in SIM
    so lead-opt's similarity preference also drives query selection:

        score = (clip(-DS, 0, ds_max) / ds_max) * QED * SA_norm * SIM   (∈ [0,1])

    Records every queried SMILES (DS, QED, SA, SIM, score) for CSV logging
    and budget accounting.
    """

    def __init__(self, target: str, start_smiles: str, sim_thr: float,
                 max_oracle_calls: int = 10000, ds_max: float = 20.0):
        self.target = target
        self.start_smiles = start_smiles
        self.sim_thr = sim_thr
        self.max_oracle_calls = max_oracle_calls
        self.ds_max = float(ds_max)

        start_mol = Chem.MolFromSmiles(start_smiles)
        self.start_fp = AllChem.GetMorganFingerprintAsBitVect(start_mol, 2, 2048)
        self.predictor = DockingVina(target)
        self.mol_buffer: dict[str, dict] = {}  # smi -> {ds, qed, sa, sim, score, idx}

    def _composite(self, ds: float, qed: float, sa: float, sim: float) -> float:
        """Multi-objective composite ∈ [0, 1]. See class docstring."""
        ds_norm = float(np.clip(-ds, 0.0, self.ds_max) / self.ds_max)
        return ds_norm * np.clip(float(qed)/0.6,0,1)**2 * np.clip(float(sa)/(2/3),0,1) * np.clip(float(sim)/0.4,0,1)**2

    @staticmethod
    def _qed(mol):
        try:
            return float(QED.qed(mol))
        except Exception:
            return 0.0

    @staticmethod
    def _sa_norm(mol):
        try:
            return (10.0 - float(sascorer.calculateScore(mol))) / 9.0
        except Exception:
            return 0.0

    def _sim(self, mol):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        return float(DataStructs.TanimotoSimilarity(self.start_fp, fp))

    def evaluate(self, smiles_list: list[str]) -> list[dict]:
        """Return one record per input SMILES, in input order.

        Caches by canonical SMILES; only un-cached ones are docked.
        """
        records: list[dict | None] = [None] * len(smiles_list)
        to_dock_idx: list[int] = []
        to_dock_smi: list[str] = []
        for i, smi in enumerate(smiles_list):
            if smi in self.mol_buffer:
                records[i] = self.mol_buffer[smi]
                continue
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                rec = {"ds": 99.9, "qed": 0.0, "sa": 0.0, "sim": 0.0,
                       "score": 0.0, "idx": len(self.mol_buffer) + 1}
                self.mol_buffer[smi] = rec
                records[i] = rec
                continue
            to_dock_idx.append(i)
            to_dock_smi.append(smi)

        if to_dock_smi:
            ds_list = self.predictor.predict(to_dock_smi)
            for j, smi in enumerate(to_dock_smi):
                mol = Chem.MolFromSmiles(smi)
                ds = float(ds_list[j])
                qed = self._qed(mol)
                sa = self._sa_norm(mol)
                sim = self._sim(mol)
                rec = {
                    "ds": ds,
                    "qed": qed,
                    "sa": sa,
                    "sim": sim,
                    "score": self._composite(ds, qed, sa, sim),
                    "idx": len(self.mol_buffer) + 1,
                }
                self.mol_buffer[smi] = rec
                records[to_dock_idx[j]] = rec

        return records  # type: ignore[return-value]

    def __call__(self, smiles_list: list[str]) -> list[float]:
        recs = self.evaluate(smiles_list)
        return [r["score"] for r in recs]

    def __len__(self):
        return len(self.mol_buffer)

    @property
    def finish(self) -> bool:
        return len(self.mol_buffer) >= self.max_oracle_calls

    def save_csv(self, path: str):
        with open(path, "w") as f:
            for smi, r in self.mol_buffer.items():
                f.write(f"{smi},{r['ds']},{r['qed']},{r['sa']},{r['sim']},\n")


# ── ICL optimization loop ───────────────────────────────────────────────────


def lead_icl_optimize(agent, tokenizer, oracle: LeadOracle, config, csv_path: str,
                      log_path: str):
    device = config["device"]
    target = config["current_target"]
    is_chat_model = config.get("is_chat_model", True)
    n_demos = config.get("n_demos", 5)
    sim_thr = config["sim_thr"]
    start_ds = config["start_ds"]
    num_iter = config.get("num_iter", 10)
    num_gen = config.get("num_gen", 100)

    rc = config.get("reinvent", {})
    micro_bs = rc.get("micro_batch_size", 4)
    gen_micro_bs = rc.get("gen_micro_batch_size", micro_bs)
    top_k = rc.get("top_k", 50)

    pool = MolPool(max_size=config.get("pool_size", 100))

    gen_config = dict(config["generation_config"])
    temp_lo, temp_hi = config["generation_temperature"]
    gen_config["temperature"] = temp_lo
    if is_chat_model:
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [tokenizer.eos_token_id]
        if im_end_id != tokenizer.eos_token_id:
            eos_ids.append(im_end_id)
        gen_config["eos_token_id"] = eos_ids
    else:
        gen_config["eos_token_id"] = tokenizer.eos_token_id

    # Bootstrap: seed pool with start molecule + its cuts -------------------
    start_smi = oracle.start_smiles
    # Start molecule passes all gates trivially: SIM=1, and we treat its
    # QED/SA as 1 too so the bootstrap composite reflects only its DS quality.
    start_score = oracle._composite(start_ds, 1.0, 1.0, 1.0)
    pool.add([start_smi], [start_score])
    # Pre-record start molecule in oracle buffer so query lookups work
    oracle.mol_buffer.setdefault(start_smi, {
        "ds": start_ds, "qed": 1.0, "sa": 1.0, "sim": 1.0,
        "score": start_score, "idx": 1,
    })

    log = open(log_path, "w")
    # truncate/create csv
    open(csv_path, "w").close()

    t_start = time()
    step = 0
    best_ds = start_ds  # lower = better
    pass_count = 0

    while step < num_iter and not oracle.finish:
        agent.eval()
        batch_size = min(num_gen, max(1, config.get("max_oracle_calls", 1000) - len(oracle)))

        # ── 1. Build prompts ────────────────────────────────────────────
        prompts: list[str] = []
        query_smiles_list: list[str] = []
        pool_sorted = pool.get_sorted()

        # Use ICL once we have enough recorded successful pairs; otherwise
        # fall back to direct-instruction prompts seeded by pool members.
        icl_threshold = config.get("icl_min_pairs", 20)
        for _ in range(batch_size):
            if len(pool.pair_history) >= icl_threshold:
                result = pool.build_icl_demos(n_demos, target)
                if result:
                    instruction, demos_text, q_smi = result
                    prompts.append(format_prompt(instruction, demos_text,
                                                 tokenizer, is_chat_model))
                    query_smiles_list.append(q_smi)
                    continue
            # bias toward start molecule and high-scoring pool members
            q_smi = random.choice([start_smi] + [s for s, _ in pool_sorted[:10]])
            
            prompts.append(format_direct_prompt(q_smi, 'qed', tokenizer,
                                                is_chat_model))
            query_smiles_list.append(q_smi)

        # ── 2. Generate ─────────────────────────────────────────────────
        max_ctx = config.get("max_context_length", 2048) - gen_config["max_new_tokens"]
        completion_texts: list[str] = []
        prompt_decoded_texts: list[str] = []
        for gb in range(0, len(prompts), gen_micro_bs):
            gb_prompts = prompts[gb:gb + gen_micro_bs]
            data = tokenizer(gb_prompts, return_tensors="pt", padding=True).to(device)
            if "token_type_ids" in data:
                del data["token_type_ids"]
            for k in data:
                data[k] = data[k][:, -max_ctx:]
            input_len = data["input_ids"].shape[1]
            with torch.no_grad():
                output = agent.generate(**data, **gen_config)

            prompt_ids = output[:, :input_len]
            decoded_full = tokenizer.batch_decode(output, skip_special_tokens=False)
            decoded_prompts = tokenizer.batch_decode(prompt_ids, skip_special_tokens=False)
            pad_tok = tokenizer.pad_token or ""
            for df, dp in zip(decoded_full, decoded_prompts):
                df_clean = (df.replace(pad_tok, "") if pad_tok else df).replace("<smi>", "")
                dp_clean = (dp.replace(pad_tok, "") if pad_tok else dp).replace("<smi>", "")
                if df_clean.startswith(dp_clean):
                    dg = df_clean[len(dp_clean):]
                else:
                    marker = "<|im_start|>assistant\n"
                    if marker in df_clean:
                        dg = df_clean.split(marker, 1)[1]
                        dp_clean = df_clean[: df_clean.index(marker) + len(marker)]
                    else:
                        dg = df_clean[len(dp_clean):]
                dg_trim = dg.split("<|endoftext|>")[0]
                prompt_decoded_texts.append(dp_clean)
                completion_texts.append(dg_trim)
            del data, output
            gc.collect()
            torch.cuda.empty_cache()

        # ── 3. Parse output ──────────────────────────────────────────────
        parsed = []  # (smi, q_smi, frag_src, frag_tgt)
        sminone = smirepeat = 0
        for i, completion in enumerate(completion_texts):
            smi = parse_result_smiles(completion)
            if smi is None:
                sminone += 1
                continue
            if smi in oracle.mol_buffer:
                smirepeat += 1
                continue
            if any(s == smi for s, _, _, _ in parsed):
                smirepeat += 1
                continue
            mod = parse_modification(completion)
            fs = mod[0] if mod else ""
            ft = mod[1] if mod else ""
            parsed.append((smi, query_smiles_list[i], fs, ft))
        parsed=parsed[:100]

        print(f"step {step}: gen={len(completion_texts)} valid={len(parsed)} "
              f"none={sminone} repeat={smirepeat}")
        if not parsed:
            step += 1
            continue

        # ── 4. Score ─────────────────────────────────────────────────────
        smiles_list = [p[0] for p in parsed]
        recs = oracle.evaluate(smiles_list)

        # ── 5. CSV record (matches run.py format) ────────────────────────
        with open(csv_path, "a") as f:
            for smi, r in zip(smiles_list, recs):
                f.write(f"{smi},{r['ds']},{r['qed']},{r['sa']},{r['sim']},\n")

        # ── 6. Lead-opt filter: feed only valid leads back to ICL pool ───
        kept = []  # (smi, q_smi, fs, ft, rec)
        factor=0.8
        for (smi, q_smi, fs, ft), r in zip(parsed, recs):
            # rv > start_prop (i.e. -ds > -start_ds) AND qed/sa/sim thresholds
            if (-r["ds"]) > (-start_ds) and r["qed"] >= 0.6*factor and \
               r["sa"] >= (6.0 / 9.0) and r["sim"] >= sim_thr:
                kept.append((smi, q_smi, fs, ft, r))
            elif (-r["ds"]) < (-start_ds):
                r=oracle.mol_buffer[q_smi]
                if r["qed"] >= 0.6*factor and \
               r["sa"] >= (6.0 / 9.0) and r["sim"] >= sim_thr:
                    kept.append((q_smi, smi, ft, fs, r))
        pass_count += len(kept)

        if kept:
            kept_scores = [k[4]["score"] for k in kept]
            # cap pool growth with top-k by score
            order = np.argsort(kept_scores)[::-1][:top_k].tolist()
            kept = [kept[i] for i in order]
            pool.add([k[0] for k in kept], [k[4]["score"] for k in kept])
            for smi, q_smi, fs, ft, r in kept:
                q_score = oracle.mol_buffer.get(q_smi, {}).get("score", 0.0)
                pool.add_pair(q_smi, smi, fs, ft, q_score, r["score"])

        # Track best
        cur_min_ds = min(r["ds"] for r in recs)
        if cur_min_ds < best_ds:
            best_ds = cur_min_ds

        log.write(
            f"step {step}: best_ds={best_ds:.3f}, kept={len(kept)} / "
            f"{len(parsed)}, pool={len(pool)}, pairs={len(pool.pair_history)}, "
            f"budget={len(oracle)}, total_pass={pass_count}\n"
        )
        log.flush()
        print(f"[Iter {step + 1:03d}] best DS: {best_ds:.3f} | "
              f"pass: {len(kept)}/{len(parsed)} | budget: {len(oracle)}")

        # ── 7. Anneal temperature ────────────────────────────────────────
        max_calls = config.get("max_oracle_calls", 10000)
        if max_calls > batch_size:
            gen_config["temperature"] += (
                batch_size / (max_calls - batch_size) * (temp_hi - temp_lo)
            )
            gen_config["temperature"] = min(gen_config["temperature"], temp_hi)

        step += 1
        gc.collect()
        torch.cuda.empty_cache()

    log.write(f"\n{time() - t_start:.2f} sec elapsed\n")
    log.close()


# ── Entry point ─────────────────────────────────────────────────────────────


def parse_arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--config_default", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("-o", "--oracle_name", type=str, default=None,
                   choices=["parp1", "fa7", "5ht1b", "braf", "jak2"],
                   help="overrides config['targets'] when set")
    p.add_argument("-i", "--start_mol_idx", type=int, default=None)
    p.add_argument("-d", "--sim_thr", type=float, default=None)
    p.add_argument("-s", "--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_arguments()
    config = yaml.safe_load(open(args.config_default))
    os.makedirs(args.output_dir, exist_ok=True)

    if args.sim_thr is not None:
        config["sim_thr"] = args.sim_thr
    if args.start_mol_idx is not None:
        config["start_mol_idx"] = args.start_mol_idx
    if args.seed is not None:
        config["seeds"] = [args.seed]
    if args.oracle_name is not None:
        config["targets"] = [args.oracle_name]

    checkpoint = config["checkpoint_path"]
    is_chat = "qwen" in checkpoint.lower() or "chat" in checkpoint.lower()
    config["is_chat_model"] = config.get("is_chat_model", is_chat)
    print(f"Model: {checkpoint}  (chat={config['is_chat_model']})")

    tokenizer = Qwen3MolTokenizer.from_pretrained(
        config.get("tokenizer_path", checkpoint),
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    actives_csv = os.path.join(ROOT_DIR, "docking", "actives.csv")
    actives = pd.read_csv(actives_csv)

    targets = config.get("targets", ["parp1"])
    seeds = config.get("seeds", [0])
    start_mol_idx = config.get("start_mol_idx", 0)
    sim_thr = config["sim_thr"]

    for target in targets:
        df_t = actives[actives["target"] == target]
        start_smiles = df_t["smiles"].iloc[start_mol_idx]
        start_ds = float(df_t["DS"].iloc[start_mol_idx])
        config["start_ds"] = start_ds
        config["current_target"] = target

        for seed in seeds:
            set_seed(seed)
            tag = f"{target}_id{start_mol_idx}_thr{sim_thr}_{seed}"
            csv_path = os.path.join(args.output_dir, f"icl_{tag}.csv")
            log_path = os.path.join(args.output_dir, f"icl_{tag}.log")

            print(f"\n{'='*60}")
            print(f"LEAD-ICL | target={target} | start_idx={start_mol_idx} "
                  f"| seed={seed}")
            print(f"start SMILES: {start_smiles}")
            print(f"start DS:     {start_ds}")
            print(f"{'='*60}")

            oracle = LeadOracle(
                target=target,
                start_smiles=start_smiles,
                sim_thr=sim_thr,
                max_oracle_calls=config.get("max_oracle_calls", 10000),
                ds_max=config.get("ds_max", 20.0),
            )

            agent = AutoModelForCausalLM.from_pretrained(
                checkpoint, torch_dtype=torch.bfloat16,
            ).to(config["device"])

            lead_icl_optimize(agent, tokenizer, oracle, config,
                              csv_path=csv_path, log_path=log_path)
            oracle.save_csv(csv_path.replace(".csv", "_full.csv"))

            del agent, oracle
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
