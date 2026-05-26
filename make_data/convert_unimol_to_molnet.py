import argparse
import os
import pickle
from pathlib import Path

import lmdb
import pandas as pd

# Map output task name -> (lmdb subfolder, raw CSV filename, smiles column in raw)
TASKS = {
    "bbbp":     ("bbbp",     "bbbp.csv",     "smiles"),
    "bace":     ("bace",     "bace.csv",     "mol"),
    "clintox":  ("clintox",  "clintox.csv",  "smiles"),
    "sider":    ("sider",    "sider.csv",    "smiles"),
    "tox21":    ("tox21",    "tox21.csv",    "smiles"),
    "esol":     ("esol",     "esol.csv",     "smiles"),
    "freesolv": ("freesolv", "freesolv.csv", "smiles"),
    "lipo":     ("lipo",     "lipo.csv",     "smiles"),
    "qm9":      ("qm9dft",   "qm9.csv",      "smiles"),
    "hiv":      ("hiv",      "hiv.csv.gz",   "smiles"),
}

SPLITS = ["train", "valid", "test"]


def read_ori_index_and_smi(lmdb_path: str):
    env = lmdb.open(
        lmdb_path, subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False, max_readers=256,
    )
    txn = env.begin()
    rows = []
    for k in txn.cursor().iternext(values=False):
        d = pickle.loads(txn.get(k))
        rows.append((int(d["ori_index"]), d["smi"]))
    env.close()
    return rows


def convert_task(task: str, src_root: Path, out_root: Path):
    lmdb_sub, raw_file, smi_col = TASKS[task]
    raw_path = src_root / "raw_data" / raw_file
    df_raw = pd.read_csv(raw_path)

    out_dir = out_root / task
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for split in SPLITS:
        lmdb_path = src_root / lmdb_sub / f"{split}.lmdb"
        pairs = read_ori_index_and_smi(str(lmdb_path))
        indices = [i for i, _ in pairs]

        df_split = df_raw.iloc[indices].reset_index(drop=True)

        # Sanity check: SMILES in lmdb must match the SMILES at ori_index
        lmdb_smis = [s for _, s in pairs]
        raw_smis = df_split[smi_col].tolist()
        mism = [(i, a, b) for i, (a, b) in enumerate(zip(lmdb_smis, raw_smis)) if a != b]
        if mism:
            raise RuntimeError(
                f"{task}/{split}: {len(mism)} SMILES mismatch between lmdb and raw CSV; "
                f"first={mism[0]}"
            )

        # Normalize to `smiles` column for molnet consistency
        if smi_col != "smiles":
            df_split = df_split.rename(columns={smi_col: "smiles"})

        out_path = out_dir / f"{split}.csv"
        df_split.to_csv(out_path, index=False)
        summary.append(f"  {split}: {len(df_split):6d} -> {out_path}")

    print(f"[{task}] cols={list(df_raw.columns)}")
    for line in summary:
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default="../sme_data/molecular_property_prediction",
        help="Uni-Mol molecular_property_prediction root",
    )
    ap.add_argument(
        "--out",
        default="../property_prediction/molnet_unimol",
        help="Output directory (molnet-style)",
    )
    ap.add_argument(
        "--tasks", nargs="*", default=list(TASKS.keys()),
        help="Subset of tasks to convert",
    )
    args = ap.parse_args()

    src_root = Path(args.src)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        if task not in TASKS:
            print(f"skip unknown task: {task}")
            continue
        convert_task(task, src_root, out_root)


if __name__ == "__main__":
    main()
