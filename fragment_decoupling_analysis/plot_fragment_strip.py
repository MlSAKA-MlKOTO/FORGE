"""Per-fragment attribution distribution strip plot.

For one (model, property): top-K most frequent fragments, one row each,
horizontal jittered dots = per-molecule attri_mean. Dots colored by env
(top env clusters get distinct colors; tail envs in gray) so you can
visually see same-fragment / different-env clusters separating.

This is the picture-form of the decoupling story.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps
from pathlib import Path
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).parent))
from run_unimol_experiment import load_preprocessed, collect_smiles_and_records
from compare_ecfp_radius import find_env

RESULTS = Path('/data/qingczhang/molecule/SME/fragment_decoupling_analysis/results')
OUT = Path('/data/qingczhang/molecule/SME/paperwork/icml2026/fig_fragment_strip.pdf')
OUT.parent.mkdir(parents=True, exist_ok=True)

# Config: pick model + property + radius + top-K fragments to show
MODEL_PREFIX = 'chemberta'    # 'unimol' | 'chemberta'
MODEL_LABEL = 'ChemBERTa'
PROPERTY = 'ESOL'
RADIUS = 2
TOP_K_FRAG = 30
TOP_ENV_PER_FRAG = 4          # color the top-N envs per fragment, rest in gray
NUM_FILES = 10
MAX_MOL = 10000


def main():
    print('Loading data + recomputing envs at r=2 ...')
    processed = load_preprocessed(num_files=NUM_FILES)
    smi_list, records = collect_smiles_and_records(processed, max_mol=MAX_MOL)

    # Recompute env to match findenv pipeline
    mol_cache, env_cache = {}, {}
    envs = []
    for rec in records:
        smi = rec['full_smi']
        mk = tuple(sorted(rec['mask_atoms']))
        key = (smi, mk)
        if key not in env_cache:
            if smi not in mol_cache:
                mol_cache[smi] = Chem.MolFromSmiles(smi)
            mol = mol_cache[smi]
            env_cache[key] = None if mol is None else find_env(mol, mk, radius=RADIUS)
        envs.append(env_cache[key])

    attr = pd.read_csv(RESULTS / f'{MODEL_PREFIX}_{PROPERTY}_attributions_topk.csv')
    attr['env'] = envs
    attr = attr[attr['env'].notna() & (attr['sub_connect_num'] <= 2)].copy()

    top_frags = attr['sub_smi'].value_counts().head(TOP_K_FRAG).index.tolist()
    print(f'Top {TOP_K_FRAG} fragments selected for {MODEL_LABEL}/{PROPERTY}')

    # Order rows by overall variance reduction (strongest decoupling on top)
    order_score = {}
    for frag in top_frags:
        fd = attr[attr['sub_smi'] == frag]
        orig_std = fd['attri_mean'].std()
        grp = fd.groupby('env')['attri_mean'].apply(list)
        grp = grp[grp.apply(len) >= 2]
        if len(grp) < 2 or orig_std <= 0:
            order_score[frag] = -np.inf
            continue
        stds = [np.std(v) for v in grp]
        sizes = [len(v) for v in grp]
        vr = (1 - np.average(stds, weights=sizes) / orig_std) * 100
        order_score[frag] = vr
    top_frags = sorted(top_frags, key=lambda f: order_score[f], reverse=True)

    # Build figure
    n_rows = len(top_frags)
    fig, ax = plt.subplots(figsize=(7.5, max(6, 0.32 * n_rows)))

    rng = np.random.default_rng(0)
    # Global x-range from 1st-99th percentile, symmetric for clarity
    all_vals = attr[attr['sub_smi'].isin(top_frags)]['attri_mean'].values
    lo, hi = np.percentile(all_vals, [0.5, 99.5])
    span = max(abs(lo), abs(hi))
    ax.axvline(0, color='gray', lw=0.6, ls='--', zorder=0)

    yticks, ylabels = [], []
    for row_idx, frag in enumerate(top_frags):
        y = n_rows - row_idx
        yticks.append(y)
        ylabels.append(f'{frag}  (n={len(attr[attr.sub_smi==frag])})')

        fd = attr[attr['sub_smi'] == frag]
        env_counts = fd['env'].value_counts()
        top_envs = env_counts.head(TOP_ENV_PER_FRAG).index.tolist()
        cmap = colormaps['tab10']
        env_colors = {e: cmap(i % 10) for i, e in enumerate(top_envs)}

        # Plot tail envs first in gray
        tail = fd[~fd['env'].isin(top_envs)]
        if len(tail):
            jitter = rng.uniform(-0.18, 0.18, size=len(tail))
            ax.scatter(tail['attri_mean'], y + jitter, s=4, c='lightgray',
                       alpha=0.5, edgecolors='none', zorder=1)
        # Plot top envs colored
        for e in top_envs:
            sub = fd[fd['env'] == e]
            jitter = rng.uniform(-0.22, 0.22, size=len(sub))
            ax.scatter(sub['attri_mean'], y + jitter, s=8,
                       c=[env_colors[e]], alpha=0.75, edgecolors='none', zorder=2)
            # env-mean tick mark
            mu = sub['attri_mean'].mean()
            ax.plot([mu, mu], [y - 0.32, y + 0.32], color=env_colors[e],
                    lw=1.4, zorder=3, solid_capstyle='butt')

        # Annotate VR on right
        ax.text(span * 1.02, y, f'VR={order_score[frag]:.1f}%',
                fontsize=7.5, va='center', ha='left', color='dimgray')

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.5, family='monospace')
    ax.set_xlabel('Attribution (full $-$ masked prediction)', fontsize=10)
    ax.set_xlim(-span, span * 1.18)
    ax.set_ylim(0.3, n_rows + 0.7)
    ax.set_title(f'{MODEL_LABEL} on {PROPERTY}: top-{TOP_K_FRAG} fragments, '
                 f'colored by ECFP$_{{r={RADIUS}}}$ environment '
                 f'(top {TOP_ENV_PER_FRAG} per row)', fontsize=10)
    ax.tick_params(axis='x', labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT, bbox_inches='tight')
    plt.savefig(OUT.with_suffix('.png'), dpi=200, bbox_inches='tight')
    print(f'Saved {OUT} and .png')


if __name__ == '__main__':
    main()
