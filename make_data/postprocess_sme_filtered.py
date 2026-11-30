"""
Post-process SME `filtered_{property}_{mode}.pickle` trajectories.

Goal: every step in a trajectory has an unambiguous, atom-map-aligned
fragment pair. The raw `sub_change` field in the filtered pickle stores
fragments with bare `*` dummy atoms (e.g. `*c1ccnc2cnn(*)c12->*C(=O)n1ccnc1*`)
which loses the correspondence between dummies on the two sides.

We recover the labeling directly from `smask_idx` (the atom indices SME
masked out) — no need to try BRICS/EFG/Murcko and hope one of them happens
to reproduce the same atom set:
  1. find every bond crossing the mask boundary (one endpoint in `smask_idx`,
     the other outside) and cut them with `Chem.FragmentOnBonds` using paired
     dummy labels (1,1), (2,2), ... — this guarantees every `[k*]` appears
     exactly twice across the resulting fragments.
  2. the fragment whose real (non-dummy) atoms all lie in `smask_idx` is
     `frag_src` (with `[k*]` labels); the rest are `other_frags`.
  3. enumerate every permutation of how the `*`s in `frag_tgt` (from
     `sub_change`) could be relabeled with those `[k*]` labels.
  4. for each candidate, `Chem.molzip` (other_frags + candidate frag_tgt)
     and compare canonical SMILES to the recorded `tgt_smi`. First hit wins.

A self-consistency check is run before step 3: molzip(other_frags + frag_src)
must reproduce `src_smi` — if it does not, this step is dropped.

Steps that fail this check are dropped (decomposition disagreement, RDKit
sanitization edge cases, etc.). Failures inside a trajectory split it into
contiguous sub-trajectories so downstream multi-turn samples never contain
broken transitions.

Input  : ./sme_data/filtered_{property}_{mode}.pickle
Output : ./sme_data/verified_{property}_{mode}.pickle
         (list[list[step_dict]] — each inner list is one contiguous sub-trajectory)

step_dict keys:
  src_smi, tgt_smi          (original SMILES, preserving upstream traversal order)
  src_value, tgt_value      (float, raw GNN output as in filtered)
  frag_src, frag_tgt        (str, with `[k*]` isotope labels, molzip-verified)
  other_frags               (list[str], the unchanged labeled fragments)
  sub_change_raw, smask_idx, sims

Usage:
  python make_data/postprocess_sme_filtered.py --num_workers 24
"""

import argparse
import os
import pickle
import re
import sys
from collections import Counter
from itertools import permutations
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


# ── small helpers ────────────────────────────────────────────────────────────

_ISOTOPE_RE = re.compile(r'\[(\d+)\*\]')


def canon(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def canon_nostereo(smi):
    """Canonical SMILES with stereo stripped — same constitutional graph
    regardless of @/@@ or E/Z annotations."""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def morgan_fp(smi, radius=2, n_bits=2048):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits, useChirality=True)


def tanimoto(smi_a, smi_b):
    fa, fb = morgan_fp(smi_a), morgan_fp(smi_b)
    if fa is None or fb is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(fa, fb)


def isotope_to_mapnum(smi):
    """`[1*]` → `[*:1]` so molzip can join via atom-map matching."""
    return _ISOTOPE_RE.sub(r'[*:\1]', smi)


def molzip_frags(labeled_frags):
    smi = '.'.join(isotope_to_mapnum(f) for f in labeled_frags)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        z = Chem.molzip(m)
    except Exception:
        return None
    if z is None:
        return None
    out = Chem.MolToSmiles(z)
    if '*' in out:                  # unmatched dummies leaked through
        return None
    return out


def find_labeled_decomposition(src_smi, atom_change):
    """Cut every bond crossing the `atom_change` boundary with paired dummy
    labels, returning (frags_labeled, masked_idx) where frags_labeled[masked_idx]
    is the fragment whose real atoms == set(atom_change). Returns None if the
    SMILES can't be parsed, the mask is empty/full, or molzip(frags) doesn't
    round-trip back to the input."""
    mol = Chem.MolFromSmiles(src_smi)
    if mol is None:
        return None
    mask = set(int(a) for a in atom_change)
    n_atoms = mol.GetNumAtoms()
    if not mask or len(mask) >= n_atoms:
        return None

    boundary = []
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (a in mask) ^ (c in mask):
            boundary.append(b.GetIdx())
    if not boundary:
        return None

    dummy_labels = [(i, i) for i in range(1, len(boundary) + 1)]
    try:
        fragmented = Chem.FragmentOnBonds(mol, boundary, dummyLabels=dummy_labels)
    except Exception:
        return None

    atom_groups = Chem.GetMolFrags(fragmented)
    try:
        frag_mols = Chem.GetMolFrags(fragmented, asMols=True)
    except Exception:
        return None
    frags_labeled = [Chem.MolToSmiles(m) for m in frag_mols]

    masked_idx = None
    for i, group in enumerate(atom_groups):
        real = [a for a in group if fragmented.GetAtomWithIdx(a).GetAtomicNum() != 0]
        if real and all(a in mask for a in real):
            masked_idx = i
            break
    if masked_idx is None:
        return None

    src_canon = canon(src_smi)
    if src_canon is None:
        return None
    zipped_src = molzip_frags(frags_labeled)
    if zipped_src is None:
        return None
    if zipped_src != src_canon:
        # stereo drift — accept if constitutional graph is the same
        if canon_nostereo(zipped_src) != canon_nostereo(src_smi):
            return None

    return frags_labeled, masked_idx


def label_frag_tgt(frag_tgt_unlabeled, dummy_labels, perm):
    parts = frag_tgt_unlabeled.split('*')
    if len(parts) - 1 != len(dummy_labels):
        return None
    out = parts[0]
    for i, p in enumerate(perm):
        out += f'[{dummy_labels[p]}*]' + parts[i + 1]
    return out


def verify_step(tgt_canon, tgt_smi_raw, frag_tgt_unlabeled, frags_labeled, match_idx):
    """Find the dummy-label permutation that best reconstructs `tgt_smi`.

    Strategy:
      1. STRICT: any perm whose `molzip` output equals `tgt_canon` exactly.
      2. FALLBACK: perms whose stereo-stripped canon equals stereo-stripped
         `tgt_canon` (constitutional match). If multiple match, pick the one
         with highest stereo-aware Morgan/Tanimoto similarity to `tgt_smi`.

    Returns (frag_tgt_labeled, other_frags, frag_src_labeled, match_kind)
    or None.
    """
    frag_src_labeled = frags_labeled[match_idx]
    dummy_labels = _ISOTOPE_RE.findall(frag_src_labeled)
    if not dummy_labels:
        return None
    if frag_tgt_unlabeled.count('*') != len(dummy_labels):
        return None

    other = [f for j, f in enumerate(frags_labeled) if j != match_idx]
    tgt_canon_ns = canon_nostereo(tgt_smi_raw)

    fallback = None  # (sim, cand, zipped)
    for perm in permutations(range(len(dummy_labels))):
        cand = label_frag_tgt(frag_tgt_unlabeled, dummy_labels, perm)
        if cand is None:
            continue
        zipped = molzip_frags(other + [cand])
        if zipped is None:
            continue
        if zipped == tgt_canon:
            return cand, other, frag_src_labeled, 'strict'
        if tgt_canon_ns is not None and canon_nostereo(zipped) == tgt_canon_ns:
            sim = tanimoto(zipped, tgt_smi_raw)
            if fallback is None or sim > fallback[0]:
                fallback = (sim, cand, zipped)

    if fallback is not None:
        _sim, cand, _zipped = fallback
        return cand, other, frag_src_labeled, 'constitution'
    return None


# ── per-step / per-trajectory processing ─────────────────────────────────────

def verify_one_row(df, i):
    """Verify the i→i+1 transition of `df`. Return step dict or None."""
    try:
        sub_change = df['sub_change'][i]
        if not sub_change or not sub_change[0]:
            return None
        split = sub_change[0].split('->')
        if len(split) != 2:
            return None
        frag_tgt_raw = split[1].strip()

        src_smi_raw = df['input'][i]
        tgt_smi_raw = df['input'][i + 1]
        src_canon = canon(src_smi_raw)
        tgt_canon = canon(tgt_smi_raw)
        if src_canon is None or tgt_canon is None:
            return None

        atom_change = df['smask_idx'][i]
        decomp = find_labeled_decomposition(src_smi_raw, atom_change)
        if decomp is None:
            return None
        frags_labeled, match_idx = decomp

        verified = verify_step(tgt_canon, tgt_smi_raw, frag_tgt_raw,
                               frags_labeled, match_idx)
        if verified is None:
            return None
        frag_tgt_labeled, other, frag_src_labeled, match_kind = verified

        return {
            # Canonical forms are only for validation; preserve the original
            # traversal for training and keep smask_idx aligned with src_smi.
            'src_smi': src_smi_raw,
            'tgt_smi': tgt_smi_raw,
            'src_value': float(df['input_value'][i]),
            'tgt_value': float(df['input_value'][i + 1]),
            'frag_src': frag_src_labeled,
            'frag_tgt': frag_tgt_labeled,
            'other_frags': other,
            'sub_change_raw': sub_change[0],
            'smask_idx': tuple(int(x) for x in atom_change),
            'sims': float(df['sims'][i + 1]) if 'sims' in df.columns else None,
            'match_kind': match_kind,
        }
    except Exception:
        return None


def process_trajectory(df):
    """Return list[list[step]] — one or more contiguous sub-trajectories.
    Failures break the chain; consecutive successful steps stay grouped."""
    if not isinstance(df, pd.DataFrame) or len(df) < 2:
        return []

    sub_trajs = []
    current = []
    for i in range(len(df) - 1):
        step = verify_one_row(df, i)
        if step is None:
            if current:
                sub_trajs.append(current)
                current = []
            continue
        # enforce continuity: tgt of previous step must match src of this one
        if current and current[-1]['tgt_smi'] != step['src_smi']:
            sub_trajs.append(current)
            current = []
        current.append(step)
    if current:
        sub_trajs.append(current)
    return sub_trajs


# ── driver ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sme_data_dir", default="./sme_data")
    p.add_argument("--properties", nargs='+',
                   default=["ESOL:higher", "BBBP:higher", "hERG:lower",
                            "lipop:higher", "Mutagenicity:lower"])
    p.add_argument("--num_workers", type=int, default=24)
    return p.parse_args()


def main():
    args = parse_args()

    for spec in args.properties:
        prop, mode = spec.split(':')
        in_path = os.path.join(args.sme_data_dir, f"filtered_{prop}_{mode}.pickle")
        out_path = os.path.join(args.sme_data_dir, f"verified_{prop}_{mode}.pickle")
        if not os.path.exists(in_path):
            print(f"[skip] {in_path} not found")
            continue

        print(f"\n=== {prop} ({mode}) ===")
        with open(in_path, 'rb') as f:
            filtered = pickle.load(f)
        n_in_steps = sum(max(0, len(d) - 1) for d in filtered if isinstance(d, pd.DataFrame))
        print(f"  trajectories in : {len(filtered)}  (raw transitions: {n_in_steps})")

        if args.num_workers > 1:
            with Pool(args.num_workers) as pool:
                results = pool.map(process_trajectory, filtered)
        else:
            results = [process_trajectory(d) for d in filtered]

        sub_trajs = [t for r in results for t in r if t]

        n_steps = sum(len(t) for t in sub_trajs)
        print(f"  sub-trajectories  : {len(sub_trajs)}")
        print(f"  verified steps    : {n_steps}  "
              f"(retention: {n_steps/max(1,n_in_steps)*100:.1f}%)")
        if sub_trajs:
            ld = Counter(len(t) for t in sub_trajs)
            print(f"  step-count dist   : {dict(sorted(ld.items()))}")

        with open(out_path, 'wb') as f:
            pickle.dump(sub_trajs, f)
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
