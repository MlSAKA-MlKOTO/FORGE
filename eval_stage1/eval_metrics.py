"""
Evaluation metrics for Stage 1 tasks.

Task types and their metrics:
- ranking / mmp_*_ranking / icl_ranking  -> Kendall's tau, Spearman rho, NDCG, top-1/top-k accuracy
- vulnerability / mmp_*_vulnerability / icl_vulnerability -> exact match accuracy
- decomposition -> fragment set F1, exact match
- molecule_design -> SMILES validity
"""

import re
import math
from collections import defaultdict
from typing import List, Optional, Tuple

from rdkit import Chem


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_fragment_list(text: str) -> List[str]:
    """Parse a dot-separated fragment list like '"[1*]C.[2*]N"' into individual fragments.

    Handles:
      - Quoted: "[1*]C.[2*]N"  or  \u201c[1*]C.[2*]N\u201d
      - Unquoted: [1*]C.[2*]N
      - Entries with score annotations: "[1*]C" (score: 0.47) > "[2*]N" (score: 0.12)
    """
    text = text.strip()

    # Handle score-annotated format first (before stripping quotes)
    # Pattern: "frag1" (score: X) > "frag2" (score: Y)
    if '(score:' in text:
        frags = re.findall(r'[""\u201c\u201d]([^""\u201c\u201d]+)[""\u201c\u201d]\s*\(score:', text)
        
        if frags:
            return frags

    # Strip outer quotes
    text = text.strip('"').strip('\u201c').strip('\u201d')

    # Standard dot-separated format
    frags = _split_smiles_fragments(text)
    return [f.strip() for f in frags if f.strip()]


def _split_smiles_fragments(text: str) -> List[str]:
    """Split dot-separated SMILES fragments, respecting brackets."""
    frags = []
    depth = 0
    current = []
    for ch in text:
        if ch in '([':
            depth += 1
            current.append(ch)
        elif ch in ')]':
            depth -= 1
            current.append(ch)
        elif ch == '.' and depth == 0:
            frags.append(''.join(current))
            current = []
        else:
            current.append(ch)
    if current:
        frags.append(''.join(current))
    return frags


def canonicalize_smiles(smi: str) -> Optional[str]:
    """Canonicalize a SMILES string. Returns None if invalid."""
    try:
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def canonicalize_fragment(frag: str) -> str:
    """Canonicalize a fragment SMILES, falling back to original string."""
    c = canonicalize_smiles(frag)
    return c if c is not None else frag


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def kendall_tau(pred: List[str], gold: List[str]) -> float:
    """Kendall's tau between predicted and gold ranking.

    Only considers items present in both lists.
    Returns value in [-1, 1], where 1 = perfect agreement.
    """
    # Map gold items to their rank
    common = [x for x in pred if x in set(gold)]
    if len(common) < 2:
        return 0.0

    gold_rank = {x: i for i, x in enumerate(gold)}
    pred_rank = {x: i for i, x in enumerate(pred)}

    concordant = 0
    discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a, b = common[i], common[j]
            pred_order = pred_rank[a] - pred_rank[b]
            gold_order = gold_rank[a] - gold_rank[b]
            if pred_order * gold_order > 0:
                concordant += 1
            elif pred_order * gold_order < 0:
                discordant += 1

    n_pairs = concordant + discordant
    if n_pairs == 0:
        return 0.0
    return (concordant - discordant) / n_pairs


def spearman_rho(pred: List[str], gold: List[str]) -> float:
    """Spearman rank correlation between predicted and gold ranking."""
    common = [x for x in gold if x in set(pred)]
    n = len(common)
    if n < 2:
        return 0.0

    gold_rank = {x: i for i, x in enumerate(gold)}
    pred_rank = {x: i for i, x in enumerate(pred)}

    d_sq = sum((gold_rank[x] - pred_rank[x]) ** 2 for x in common)
    return 1 - (6 * d_sq) / (n * (n ** 2 - 1))


def ndcg(pred: List[str], gold: List[str], k: Optional[int] = None) -> float:
    """Normalized Discounted Cumulative Gain.

    Assigns relevance scores n, n-1, ..., 1 based on gold ranking position.
    """
    n = len(gold)
    if n == 0:
        return 0.0
    if k is None:
        k = n
    k = min(k, n)

    # Relevance: best item gets score n, worst gets 1
    relevance = {x: n - i for i, x in enumerate(gold)}

    # DCG for predicted order
    dcg = 0.0
    for i, item in enumerate(pred[:k]):
        rel = relevance.get(item, 0)
        dcg += rel / math.log2(i + 2)  # i+2 because log2(1)=0

    # Ideal DCG
    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def top_k_accuracy(pred: List[str], gold: List[str], k: int = 1) -> float:
    """Whether the top-k predicted items match the top-k gold items (as sets)."""
    pred_top = set(pred[:k])
    gold_top = set(gold[:k])
    if not gold_top:
        return 0.0
    return len(pred_top & gold_top) / len(gold_top)


def exact_match_ranking(pred: List[str], gold: List[str]) -> float:
    """Whether predicted ranking exactly matches gold (order-sensitive)."""
    return 1.0 if pred == gold else 0.0


# ---------------------------------------------------------------------------
# Vulnerability metrics
# ---------------------------------------------------------------------------

def vulnerability_exact_match(pred_text: str, gold_text: str) -> float:
    """Check if the predicted weakest fragment matches the gold answer."""
    pred_frag = pred_text.strip().strip('"')
    gold_frag = gold_text.strip().strip('"')

    # Try canonical comparison
    pred_c = canonicalize_fragment(pred_frag)
    gold_c = canonicalize_fragment(gold_frag)

    if pred_c == gold_c:
        return 1.0
    # Fallback: string match
    if pred_frag == gold_frag:
        return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Decomposition metrics
# ---------------------------------------------------------------------------

def parse_decomposition_output(text: str) -> Tuple[List[str], Optional[List[str]]]:
    """Parse decomposition output.

    Expected format:
        Fragment: "[1*]C#N.[2*]CO.[3*]O.[1*]c1ccc2..."
        Atom Indices: (0, 1).(19, 20).(25,).(2, 3, ...)

    Returns (fragments, atom_index_groups_or_None).
    """
    frags = []
    indices = None

    frag_match = re.search(r'Fragment:\s*"(.*?)"', text)
    if frag_match:
        frags = _split_smiles_fragments(frag_match.group(1))

    idx_match = re.search(r'Atom Indices:\s*(.*)', text)
    if idx_match:
        raw = idx_match.group(1).strip()
        # Split on ")." pattern
        groups = re.findall(r'\(([^)]*)\)', raw)
        indices = []
        for g in groups:
            nums = [int(x.strip()) for x in g.split(',') if x.strip()]
            indices.append(sorted(nums))

    return frags, indices


def decomposition_fragment_f1(pred_text: str, gold_text: str) -> dict:
    """Compute fragment-level precision, recall, F1 for decomposition."""
    pred_frags, _ = parse_decomposition_output(pred_text)
    gold_frags, _ = parse_decomposition_output(gold_text)

    pred_set = set(canonicalize_fragment(f) for f in pred_frags)
    gold_set = set(canonicalize_fragment(f) for f in gold_frags)

    if not pred_set and not gold_set:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    if not pred_set or not gold_set:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1}


# ---------------------------------------------------------------------------
# Molecule design metrics
# ---------------------------------------------------------------------------

def smiles_validity(text: str) -> float:
    """Check if the output contains a valid SMILES."""
    smi = text.strip().strip('"')
    mol = Chem.MolFromSmiles(smi)
    return 1.0 if mol is not None else 0.0


# ---------------------------------------------------------------------------
# Dispatch: compute metrics for a single (pred, gold, task) triple
# ---------------------------------------------------------------------------

RANKING_TASKS = {
    'ranking', 'mmp_direct_ranking', 'mmp_icl_no_desc_ranking',
    'mmp_icl_with_desc_ranking', 'icl_ranking',
}

VULNERABILITY_TASKS = {
    'vulnerability', 'mmp_direct_vulnerability', 'mmp_icl_no_desc_vulnerability',
    'mmp_icl_with_desc_vulnerability', 'icl_vulnerability',
}


def compute_metrics(pred_text: str, gold_text: str, task: str) -> dict:
    """Compute all relevant metrics for a single prediction."""
    metrics = {}
    # if task=='mmp_icl_no_desc_vulnerability_magnitude':
    #     import pdb;pdb.set_trace()
    if task in RANKING_TASKS:
        # import pdb;pdb.set_trace()
        pred_frags = parse_fragment_list(pred_text)
        gold_frags = parse_fragment_list(gold_text)
        # Canonicalize for fair comparison
        pred_canon = [canonicalize_fragment(f) for f in pred_frags]
        gold_canon = [canonicalize_fragment(f) for f in gold_frags]

        metrics['kendall_tau'] = kendall_tau(pred_canon, gold_canon)
        metrics['spearman_rho'] = spearman_rho(pred_canon, gold_canon)
        metrics['ndcg'] = ndcg(pred_canon, gold_canon)
        metrics['top1_acc'] = top_k_accuracy(pred_canon, gold_canon, k=1)
        metrics['top3_acc'] = top_k_accuracy(pred_canon, gold_canon, k=3)
        metrics['exact_match'] = exact_match_ranking(pred_canon, gold_canon)
        metrics['n_pred_frags'] = len(pred_frags)
        metrics['n_gold_frags'] = len(gold_frags)

    elif task in VULNERABILITY_TASKS:
        metrics['exact_match'] = vulnerability_exact_match(pred_text, gold_text)

    elif task == 'decomposition':
        frag_metrics = decomposition_fragment_f1(pred_text, gold_text)
        metrics.update(frag_metrics)

    elif task == 'molecule_design':
        metrics['validity'] = smiles_validity(pred_text)

    return metrics


# ---------------------------------------------------------------------------
# Aggregate metrics across samples
# ---------------------------------------------------------------------------

def aggregate_metrics(all_metrics: List[dict]) -> dict:
    """Average metrics across a list of per-sample metric dicts."""
    if not all_metrics:
        return {}
    agg = defaultdict(list)
    for m in all_metrics:
        for k, v in m.items():
            agg[k].append(v)
    return {k: sum(v) / len(v) for k, v in agg.items()}
