"""Validate labeled MMP decompositions and align target SMILES to source text."""

import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

from rdkit import Chem


_ISOTOPE_DUMMY = re.compile(r'\[(\d+)\*\]')
_TOKENS = re.compile(r'\[[^\]]+\]|Br|Cl|%\d{2}|.')


def _parse_fragment(smi):
    return Chem.MolFromSmiles(_ISOTOPE_DUMMY.sub(r'[*:\1]', smi))


def _reconstruct(context, variable):
    """Join all variable components, retaining provenance on context atoms."""
    core, replacement = _parse_fragment(context), _parse_fragment(variable)
    if core is None or replacement is None:
        return None
    labels = []
    for mol in (core, replacement):
        current = []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                label = atom.GetAtomMapNum()
                if label <= 0 or atom.GetDegree() != 1:
                    return None
                current.append(label)
            elif atom.GetAtomMapNum():
                # Real-atom maps are not attachment labels in this data format.
                return None
        labels.append(Counter(current))
    if not labels[0] or labels[0] != labels[1]:
        return None
    if any(count != 1 for count in labels[0].values()):
        return None
    for atom in core.GetAtoms():
        if atom.GetAtomicNum():
            atom.SetIntProp('_mmp_context_idx', atom.GetIdx())
    joined = Chem.molzip(Chem.CombineMols(core, replacement))
    Chem.SanitizeMol(joined)
    if any(atom.GetAtomicNum() == 0 for atom in joined.GetAtoms()):
        return None
    return joined


def _context_indices(reconstructed, original):
    """Map context atom identities to indices in the recorded full molecule."""
    match = original.GetSubstructMatch(reconstructed, useChirality=True)
    if len(match) != reconstructed.GetNumAtoms():
        match = original.GetSubstructMatch(reconstructed, useChirality=False)
    if len(match) != reconstructed.GetNumAtoms():
        return None
    return {
        atom.GetIntProp('_mmp_context_idx'): match[atom.GetIdx()]
        for atom in reconstructed.GetAtoms()
        if atom.HasProp('_mmp_context_idx')
    }


def _constitution_key(mol):
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=32768)
def align_mmp_target(src_smi, tgt_smi, context, frag_src, frag_tgt):
    """Return (target SMILES, status), or (None, reason) for invalid pairs.

    The source stays byte-for-byte unchanged. Both labeled decompositions must
    reproduce the full recorded constitutional structures; stereo differences
    in fragment reconstruction are allowed. The original target's stereo is
    preserved when serializing aligned candidates. Shared context
    atoms then get source traversal priority in the target. Try replacement
    roots too when the source starts inside the edited fragment, and choose
    the representation with greatest token overlap with the source. This is
    a bounded heuristic, not a globally minimal SMILES edit-distance solver.
    """
    try:
        source = Chem.MolFromSmiles(src_smi)
        target = Chem.MolFromSmiles(tgt_smi)
        if source is None or target is None:
            return None, 'invalid_smiles'
        rebuilt_src = _reconstruct(context, frag_src)
        rebuilt_tgt = _reconstruct(context, frag_tgt)
        if rebuilt_src is None or rebuilt_tgt is None:
            return None, 'invalid_decomposition'
        tgt_key = Chem.MolToSmiles(target)
        if (_constitution_key(rebuilt_src) != _constitution_key(source)
                or _constitution_key(rebuilt_tgt) != _constitution_key(target)):
            return None, 'reconstruction_mismatch'
    except Exception:
        return None, 'invalid_decomposition'

    try:
        src_indices = _context_indices(rebuilt_src, source)
        tgt_indices = _context_indices(rebuilt_tgt, target)
        if not src_indices or not tgt_indices or src_indices.keys() != tgt_indices.keys():
            return tgt_smi, 'fallback'
        shared = sorted(src_indices, key=src_indices.get)
        common_order = [tgt_indices[idx] for idx in shared]
        common_set = set(common_order)
        edited_order = [idx for idx in range(target.GetNumAtoms()) if idx not in common_set]
        order = common_order + edited_order
        reordered = Chem.RenumberAtoms(target, order)
        if src_indices[shared[0]] == 0:
            roots = [0]
        else:
            # The source's initial atom was replaced. Try possible starts in
            # the replacement, plus the first shared atom, with bounded cost.
            roots = [0] + list(range(len(common_order), len(order)))[:32]

        src_tokens = _TOKENS.findall(src_smi)

        def similarity(smi):
            return SequenceMatcher(None, src_tokens, _TOKENS.findall(smi), autojunk=False).ratio()

        best, best_score = tgt_smi, similarity(tgt_smi)
        for root in roots:
            candidate = Chem.MolToSmiles(reordered, canonical=False, rootedAtAtom=root)
            score = similarity(candidate)
            if score > best_score:
                parsed = Chem.MolFromSmiles(candidate)
                if parsed is not None and Chem.MolToSmiles(parsed) == tgt_key:
                    best, best_score = candidate, score
        return best, 'aligned' if best != tgt_smi else 'unchanged'
    except Exception:
        # Structural validation already passed; serialization failure should
        # preserve the verified original representation.
        return tgt_smi, 'fallback'
