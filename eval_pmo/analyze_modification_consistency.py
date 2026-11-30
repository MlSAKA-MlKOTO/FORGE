"""Compare the generated Result with the generated Modification in PMO history.

Usage: /path/to/python analyze_modification_consistency.py whole_history.jsonl
Requires RDKit and uses a reproducible uniform sample of JSONL rows.
"""

import argparse
from collections import Counter
import json
import random

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA


RDLogger.DisableLog("rdApp.*")


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol else None


def canonical_no_stereo(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def normalized_dummy(smiles):
    import re
    return re.sub(r"\[\*:(\d+)\]", r"[\1*]", smiles)


def join_at_dummies(scaffold, replacement):
    left, right = Chem.MolFromSmiles(scaffold), Chem.MolFromSmiles(replacement)
    if left is None or right is None:
        return None
    molecule = Chem.RWMol(Chem.CombineMols(left, right))
    dummies = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 0:
            dummies.setdefault(atom.GetIsotope(), []).append(atom.GetIdx())
    remove = []
    for indices in dummies.values():
        if len(indices) != 2:
            return None
        a, b = indices
        na = [atom.GetIdx() for atom in molecule.GetAtomWithIdx(a).GetNeighbors()]
        nb = [atom.GetIdx() for atom in molecule.GetAtomWithIdx(b).GetNeighbors()]
        if not na or not nb:
            return None
        molecule.AddBond(na[0], nb[0], Chem.BondType.SINGLE)
        remove.extend(indices)
    for index in sorted(remove, reverse=True):
        molecule.RemoveAtom(index)
    try:
        Chem.SanitizeMol(molecule)
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    except (ValueError, RuntimeError):
        return None


def reconstruct(source, old, new):
    """Return (first result as in reinvent_optimize.py, all valid results, source matched)."""
    source_mol = Chem.MolFromSmiles(source)
    old_can = canonical(old)
    if source_mol is None or old_can is None or canonical(new) is None:
        return None, set(), False
    results = set()
    matched = False
    first = None
    try:
        cuts = rdMMPA.FragmentMol(source_mol, maxCuts=1, resultsAsMols=False)
    except (ValueError, RuntimeError):
        return None, results, matched
    for _, chains in cuts:
        if not chains:
            continue
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        for i in range(2):
            if canonical(normalized_dummy(parts[i])) == old_can:
                matched = True
                result = join_at_dummies(normalized_dummy(parts[1 - i]), new)
                if result:
                    results.add(result)
                    if first is None:
                        first = result
    return first, results, matched


def delta_summary(values):
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    return {"n": n, "mean": sum(values) / n, "median": values[n // 2],
            "improved_fraction": sum(value > 0 for value in values) / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("history")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.history, encoding="utf-8") as stream:
        population = sum(1 for _ in stream)
    sampled = set(random.Random(args.seed).sample(
        range(population), min(population, args.sample_size)))
    counts = Counter()
    deltas = {name: [] for name in ("all", "reconstructable", "strict_match",
                                     "strict_mismatch", "no_stereo_match",
                                     "no_stereo_mismatch")}
    examples = []
    with open(args.history, encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index not in sampled:
                continue
            row = json.loads(line)
            counts["total"] += 1
            delta = row["score"] - row["src_score"]
            deltas["all"].append(delta)
            source, target = row["src_smi"], row["tgt_smi"]
            target_can = canonical(target)
            has_mod = bool(row.get("frag_src") and row.get("frag_tgt"))
            if has_mod:
                counts["mod_present"] += 1
                first, results, matched = reconstruct(source, row["frag_src"], row["frag_tgt"])
                counts["old_fragment_found_in_source"] += matched
                counts["mod_reconstructable"] += first is not None
                counts["first_result_matches_target"] += first is not None and first == target_can
                counts["any_result_matches_target"] += target_can in results
                strict = first is not None and first == target_can
                no_stereo = first is not None and canonical_no_stereo(first) == canonical_no_stereo(target)
                counts["first_result_matches_target_no_stereo"] += no_stereo
                counts["any_result_matches_target_no_stereo"] += (
                    canonical_no_stereo(target) in {canonical_no_stereo(item) for item in results}
                )
                if first is not None:
                    deltas["reconstructable"].append(delta)
                    deltas["strict_match" if strict else "strict_mismatch"].append(delta)
                    if no_stereo:
                        deltas["no_stereo_match"].append(delta)
                    else:
                        deltas["no_stereo_mismatch"].append(delta)
                if first is not None and first != target_can and len(examples) < 5:
                    examples.append({"row": index + 1, "src": source, "tgt": target,
                                     "reconstructed": first, "frag_src": row["frag_src"],
                                     "frag_tgt": row["frag_tgt"]})
    total = counts["total"]
    output = {
        "sampling": {"population": population, "sample_size": total, "seed": args.seed,
                     "method": "uniform random sample without replacement over JSONL rows"},
        "counts": dict(counts),
        "rates": {
            "mod_present_per_row": counts["mod_present"] / total,
            "reconstructable_per_mod": counts["mod_reconstructable"] / counts["mod_present"] if counts["mod_present"] else None,
            "strict_match_per_reconstructable": counts["first_result_matches_target"] / counts["mod_reconstructable"] if counts["mod_reconstructable"] else None,
            "strict_match_per_row": counts["first_result_matches_target"] / total,
            "any_cut_match_per_row": counts["any_result_matches_target"] / total,
            "no_stereo_match_per_reconstructable": counts["first_result_matches_target_no_stereo"] / counts["mod_reconstructable"] if counts["mod_reconstructable"] else None,
            "no_stereo_match_per_row": counts["first_result_matches_target_no_stereo"] / total,
            "any_cut_no_stereo_match_per_row": counts["any_result_matches_target_no_stereo"] / total,
        },
        "score_delta_tgt_minus_src": {name: delta_summary(values) for name, values in deltas.items()},
        "mismatched_examples": examples,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
