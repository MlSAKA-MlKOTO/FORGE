"""
Exploratory: panel-(e)-style multimodal→unimodal decoupling for many fragments
across SME / Uni-Mol / ChemBERTa, on ESOL.

Saves a grid (rows=fragments, cols=models) so we can pick the most striking case.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from scipy.stats import gaussian_kde

ROOT = Path('/data/qingczhang/molecule/SME')
RESULTS = ROOT / 'fragment_decoupling_analysis' / 'results'
FIG_DIR = ROOT / 'fragment_decoupling_analysis' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    '*c1ccccc1*',     # di-sub benzene
    '*c1cccc(*)c1',   # meta-sub benzene
    '*c1ccc(*)cc1',   # para-sub benzene
    '*CCC*',          # propyl linker
    '*S*',            # thioether
    '*N1CCOCC1',      # morpholine
    '*c1ccc(F)cc1',   # 4-fluoro phenyl
    '*CC(*)=O',       # ketone w/ linker
    '*N*',            # generic NH linker
]

PALETTE = {'SME (RGCN)': '#2E86AB', 'Uni-Mol': '#E07B39', 'ChemBERTa': '#5C8A50'}


def _load_sme_attribs(prop: str, fragment: str):
    df = pd.read_csv(ROOT / 'sme_data' / f'sme_opt_detect_{prop}.csv')
    df = df.drop_duplicates(subset=['smiles', 'smask_idx'])
    df = df[df['smask_idx'] != '()']
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == fragment][['attri_mean', 'env']].copy()


def _load_attrib_csv(path: Path, fragment: str):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == fragment][['attri_mean', 'env']].copy()


def draw_one(ax, frag_df, model_name, fragment):
    if frag_df is None or len(frag_df) < 10:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return None

    all_attris = frag_df['attri_mean'].values
    x_lo = np.quantile(all_attris, 0.005)
    x_hi = np.quantile(all_attris, 0.995)
    pad = (x_hi - x_lo) * 0.08
    x_grid = np.linspace(x_lo - pad, x_hi + pad, 400)

    ax.hist(all_attris, bins=40, range=(x_lo - pad, x_hi + pad),
            density=True, color='#cccccc', alpha=0.55,
            edgecolor='white', linewidth=0.4, label=f'All (n={len(all_attris)})')
    try:
        kde_all = gaussian_kde(all_attris)
        ax.plot(x_grid, kde_all(x_grid), color='#444', lw=1.4, alpha=0.9)
    except Exception:
        pass

    env_counts = frag_df.groupby('env').size().sort_values(ascending=False)
    env_counts = env_counts[env_counts >= 5]
    top_envs = env_counts.head(4).index.tolist()
    env_colors = ['#E63946', '#2A9D8F', '#F4A261', '#6A4C93']
    n_env_drawn = 0
    for j, env in enumerate(top_envs):
        sub = frag_df[frag_df['env'] == env]['attri_mean'].values
        if len(sub) < 5:
            continue
        try:
            kde = gaussian_kde(sub)
            ax.plot(x_grid, kde(x_grid), color=env_colors[j], lw=1.8,
                    label=f'env{j+1} (n={len(sub)})')
            ax.fill_between(x_grid, 0, kde(x_grid), color=env_colors[j], alpha=0.10)
            n_env_drawn += 1
        except Exception:
            pass
    return n_env_drawn


def main(prop_csv='ESOL', prop_canonical='ESOL'):
    sns.set_theme(context='paper', style='white', font_scale=1.0)
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })

    n_rows = len(CANDIDATES)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 2.0 * n_rows + 1.0), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.96, bottom=0.04,
                        hspace=0.55, wspace=0.22)

    for i, frag in enumerate(CANDIDATES):
        sources = [
            ('SME (RGCN)', _load_sme_attribs(prop_csv, frag)),
            ('Uni-Mol',    _load_attrib_csv(RESULTS / f'unimol_{prop_canonical}_attributions.csv', frag)),
            ('ChemBERTa',  _load_attrib_csv(RESULTS / f'chemberta_{prop_canonical}_attributions.csv', frag)),
        ]
        for j, (model_name, frag_df) in enumerate(sources):
            ax = axes[i, j]
            draw_one(ax, frag_df, model_name, frag)
            ax.text(0.02, 0.98, model_name, transform=ax.transAxes,
                    ha='left', va='top', fontsize=9.5, fontweight='semibold',
                    color=PALETTE[model_name],
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.85))
            if j == 0:
                ax.set_ylabel(f'{frag}', fontsize=10, fontweight='bold',
                              family='monospace')
            if i == n_rows - 1:
                ax.set_xlabel('Fragment attribution')
            ax.legend(frameon=False, fontsize=7, loc='upper right')
            ax.grid(axis='y', alpha=0.2, linestyle=':')

    fig.suptitle(f'Per-fragment multimodal→unimodal decoupling on {prop_canonical}',
                 fontsize=13, fontweight='bold', y=0.992)

    out_png = FIG_DIR / f'fragment_decoupling_explorer_{prop_canonical}.png'
    out_pdf = FIG_DIR / f'fragment_decoupling_explorer_{prop_canonical}.pdf'
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_png)


if __name__ == '__main__':
    main('ESOL', 'ESOL')
