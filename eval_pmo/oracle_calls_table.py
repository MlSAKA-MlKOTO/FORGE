"""Build oracle-calls-vs-performance tables for PMO results.

The performance metric follows ``test.ipynb``: top-10 AUC computed after
truncating each run to a given oracle-call budget.
"""

from __future__ import annotations

import argparse
import bisect
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml


DEFAULT_RESULT_DIR = Path(__file__).resolve().parent / "result"

METHOD_LABELS = {
    "qwenatomstage2": "SME",
    "qwenatomstage2noicl": "w/o ICL",
    "qwenatomstage2wopretrain": "w/o pretrain",
}

CATEGORIES = {
    "Drug Rediscovery": [
        "albuterol_similarity",
        "celecoxib_rediscovery",
        "median1",
        "median2",
        "mestranol_similarity",
        "thiothixene_rediscovery",
        "troglitazone_rediscovery",
    ],
    "Drug MPO": [
        "amlodipine_mpo",
        "fexofenadine_mpo",
        "osimertinib_mpo",
        "perindopril_mpo",
        "ranolazine_mpo",
        "sitagliptin_mpo",
        "zaleplon_mpo",
    ],
    "Structure Constrained Design": [
        "deco_hop",
        "isomers_c7h8n2o2",
        "isomers_c9h10n2o2pf2cl",
        "scaffold_hop",
        "valsartan_smarts",
    ],
    "Drug Design": [
        "drd2",
        "gsk3b",
        "jnk3",
        "qed",
    ],
}

RESULT_FILE_RE = re.compile(r"^reinvent_icl_(.+)_(\d+)\.yaml$")


def top_auc(buffer: dict[str, list[float]], top_n: int, max_oracle_calls: int) -> float:
    """Compute the notebook top-AUC metric efficiently for ``freq_log=1``.

    ``buffer`` maps a SMILES string to ``[score, oracle_call_index]``.
    """
    ordered = sorted(buffer.values(), key=lambda value: value[1])[:max_oracle_calls]
    if not ordered:
        return float("nan")

    top_scores: list[float] = []
    top_sum = 0.0
    prev = 0.0
    auc = 0.0

    for score, _call_index in ordered:
        score = float(score)
        if len(top_scores) < top_n:
            bisect.insort(top_scores, score)
            top_sum += score
        elif score > top_scores[0]:
            top_sum += score - top_scores[0]
            top_scores.pop(0)
            bisect.insort(top_scores, score)

        current = top_sum / len(top_scores)
        auc += (current + prev) / 2.0
        prev = current

    called = len(ordered)
    if called < max_oracle_calls:
        auc += (max_oracle_calls - called) * prev

    return auc / max_oracle_calls


def load_results(result_dir: Path, methods: Iterable[str]) -> dict[str, dict[str, list[dict]]]:
    results: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for method in methods:
        method_dir = result_dir / method
        if not method_dir.is_dir():
            raise FileNotFoundError(f"Missing result directory: {method_dir}")

        for path in sorted(method_dir.glob("*.yaml")):
            match = RESULT_FILE_RE.match(path.name)
            if match is None:
                continue

            task = match.group(1)
            with path.open("r") as handle:
                results[method][task].append(yaml.safe_load(handle))

    return results


def format_mean_std(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{np.mean(values):.3f} +/- {np.std(values):.3f}"


def format_latex_mean_std(values: list[float]) -> str:
    if not values:
        return "--"
    return f"{np.mean(values):.3f} $\\pm$ {np.std(values):.3f}"


def collect_values(
    method_results: dict[str, list[dict]],
    tasks: list[str],
    budget: int,
    top_n: int,
) -> list[float]:
    values = []
    for task in tasks:
        for buffer in method_results.get(task, []):
            values.append(top_auc(buffer, top_n=top_n, max_oracle_calls=budget))
    return values


def build_markdown(
    results: dict[str, dict[str, list[dict]]],
    methods: list[str],
    budgets: list[int],
    top_n: int,
) -> str:
    lines = [
        f"Performance is top-{top_n} AUC after truncating each run to the oracle-call budget.",
        "",
        "| Category | Method | Tasks | "
        + " | ".join(f"{budget // 100}k calls" for budget in budgets)
        + " |",
        "|---|---|---:|" + "|".join("---:" for _ in budgets) + "|",
    ]

    for category, category_tasks in CATEGORIES.items():
        for method_index, method in enumerate(methods):
            available_tasks = [task for task in category_tasks if task in results[method]]
            cells = [
                format_mean_std(
                    collect_values(results[method], available_tasks, budget, top_n)
                )
                for budget in budgets
            ]
            category_cell = category if method_index == 0 else ""
            method_label = METHOD_LABELS.get(method, method)
            lines.append(
                f"| {category_cell} | {method_label} | "
                f"{len(available_tasks)}/{len(category_tasks)} | "
                + " | ".join(cells)
                + " |"
            )

    lines.extend(["", "## Overall", ""])
    lines.append(
        "| Method | " + " | ".join(f"{budget // 100}k calls" for budget in budgets) + " |"
    )
    lines.append("|---|" + "|".join("---:" for _ in budgets) + "|")
    for method in methods:
        cells = []
        for budget in budgets:
            category_means = []
            for category_tasks in CATEGORIES.values():
                available_tasks = [task for task in category_tasks if task in results[method]]
                values = collect_values(results[method], available_tasks, budget, top_n)
                if values:
                    category_means.append(float(np.mean(values)))
            cells.append(format_mean_std(category_means))
        lines.append(f"| {METHOD_LABELS.get(method, method)} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def build_latex(
    results: dict[str, dict[str, list[dict]]],
    methods: list[str],
    budgets: list[int],
    top_n: int,
) -> str:
    lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        "Category & Method & Tasks & "
        + " & ".join(f"{budget // 100}k" for budget in budgets)
        + r" \\",
        r"\midrule",
    ]

    category_names = list(CATEGORIES)
    for category_index, category in enumerate(category_names):
        category_tasks = CATEGORIES[category]
        for method_index, method in enumerate(methods):
            available_tasks = [task for task in category_tasks if task in results[method]]
            cells = [
                format_latex_mean_std(
                    collect_values(results[method], available_tasks, budget, top_n)
                )
                for budget in budgets
            ]
            category_cell = category if method_index == 0 else ""
            method_label = METHOD_LABELS.get(method, method)
            lines.append(
                f"{category_cell} & {method_label} & "
                f"{len(available_tasks)}/{len(category_tasks)} & "
                + " & ".join(cells)
                + r" \\"
            )
        if category_index != len(category_names) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate oracle-calls-vs-performance tables from PMO YAML results."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(METHOD_LABELS),
        help="Subdirectories under --result-dir to include.",
    )
    parser.add_argument("--budgets", nargs="+", type=int, default=[200, 400, 600, 800,1000])
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_RESULT_DIR / "oracle_calls_vs_performance",
        help="Output prefix. Writes <prefix>.md and <prefix>.tex.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = load_results(args.result_dir, args.methods)

    markdown = build_markdown(results, args.methods, args.budgets, args.top_n)
    latex = build_latex(results, args.methods, args.budgets, args.top_n)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    md_path = args.output_prefix.with_suffix(".md")
    tex_path = args.output_prefix.with_suffix(".tex")
    md_path.write_text(markdown)
    tex_path.write_text(latex)

    print(f"Wrote {md_path}")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
