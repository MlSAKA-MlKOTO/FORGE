"""
Three standalone motivation panels (no titles), saved separately for manual assembly:
  - panel_a_box.{png,pdf}    Per-fragment VR distribution across SME / Uni-Mol / ChemBERTa
  - panel_b_kde.{png,pdf}    Multimodal → unimodal decoupling of *N1CCOCC1 (SME, ESOL)
  - panel_c_radar.{png,pdf}  PMO radar comparing qwen vs qwen-qed vs qwen-unk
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

PALETTE_MODEL = {'SME (RGCN)': '#2E86AB', 'Uni-Mol': '#E07B39', 'ChemBERTa': '#5C8A50'}
MODEL_ORDER = ['SME (RGCN)', 'Uni-Mol', 'ChemBERTa']

PALETTE_PROMPT = {'qwen': '#3F6F9C', 'qwen-qed': '#E07B39', 'qwen-unk': '#5C8A50'}
RADAR_DATA = {
    'celecoxib_redisc.':    (0.645, 0.705, 0.597),
    'median1':              (0.307, 0.298, 0.311),
    'thioxithene_redisc.':  (0.531, 0.522, 0.556),
    'osimertinib_mpo':      (0.840, 0.834, 0.837),
    'ranolazine_mpo':       (0.728, 0.730, 0.762),
    'sitagliptin_mpo':      (0.585, 0.582, 0.621),
    'deco_hop':             (0.684, 0.693, 0.722),
    'isomers_c7h8n2o2':     (0.959, 0.967, 0.917),
    'scaffold_hop':         (0.552, 0.552, 0.516),
    'drd2':                 (0.979, 0.973, 0.968),
}


def _load_sme(prop, frag):
    df = pd.read_csv(ROOT / 'sme_data' / f'sme_opt_detect_{prop}.csv')
    df = df.drop_duplicates(subset=['smiles', 'smask_idx'])
    df = df[df['smask_idx'] != '()']
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == frag][['attri_mean', 'env']].copy()


def _setup_style():
    sns.set_theme(context='paper', style='white', font_scale=1.05)
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })


def _save(fig, name):
    fig.savefig(FIG_DIR / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('saved', FIG_DIR / f'{name}.png')


def panel_a():
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    common = ['ESOL', 'Lipophilicity', 'BBBP']
    sme = pd.read_csv(RESULTS / 'sme_all_decoupling.csv')
    um = pd.read_csv(RESULTS / 'unimol_all_decoupling.csv'); um['model'] = 'Uni-Mol'
    cb = pd.read_csv(RESULTS / 'chemberta_all_decoupling.csv'); cb['model'] = 'ChemBERTa'
    df = pd.concat([sme, um, cb], ignore_index=True)
    df = df[df['property'].isin(common)]

    sns.boxplot(data=df, x='model', y='variance_reduction',
                order=MODEL_ORDER, hue='model', palette=PALETTE_MODEL,
                ax=ax, width=0.55, fliersize=0, linewidth=1.2,
                boxprops=dict(alpha=0.85), legend=False)
    sns.stripplot(data=df, x='model', y='variance_reduction', order=MODEL_ORDER,
                  color='#222', ax=ax, size=2.5, alpha=0.45, jitter=0.22)

    medians = df.groupby('model')['variance_reduction'].median().reindex(MODEL_ORDER)
    y_top = df['variance_reduction'].max()
    for i, m in enumerate(MODEL_ORDER):
        ax.text(i, y_top + 4, f'med {medians[m]:.1f}', ha='center',
                fontsize=8.5, color='#333', fontweight='semibold')

    ax.set_xlabel('')
    ax.set_ylabel('Variance reduction (%)', fontsize=10)
    ax.grid(axis='y', alpha=0.25, linestyle=':')
    ax.set_ylim(0, df['variance_reduction'].max() * 1.18)
    for tick in ax.get_xticklabels():
        tick.set_fontsize(10)
    fig.tight_layout()
    _save(fig, 'panel_a_box')


def panel_b(fragment='*N1CCOCC1', prop='ESOL'):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    frag_df = _load_sme(prop, fragment)
    all_attris = frag_df['attri_mean'].values
    x_lo, x_hi = np.quantile(all_attris, 0.005), np.quantile(all_attris, 0.995)
    pad = (x_hi - x_lo) * 0.08
    x_grid = np.linspace(x_lo - pad, x_hi + pad, 400)

    ax.hist(all_attris, bins=40, range=(x_lo - pad, x_hi + pad),
            density=True, color='#cccccc', alpha=0.55,
            edgecolor='white', linewidth=0.4, label=f'All (n={len(all_attris)})')
    kde_all = gaussian_kde(all_attris)
    ax.plot(x_grid, kde_all(x_grid), color='#444', lw=1.6, alpha=0.9)

    env_counts = frag_df.groupby('env').size().sort_values(ascending=False)
    env_counts = env_counts[env_counts >= 5]
    top_envs = env_counts.head(4).index.tolist()
    env_colors = ['#E63946', '#2A9D8F', '#F4A261', '#6A4C93']
    for j, env in enumerate(top_envs):
        sub = frag_df[frag_df['env'] == env]['attri_mean'].values
        if len(sub) < 5:
            continue
        kde = gaussian_kde(sub)
        ax.plot(x_grid, kde(x_grid), color=env_colors[j], lw=2.0,
                label=f'env{j+1} (n={len(sub)})')
        ax.fill_between(x_grid, 0, kde(x_grid), color=env_colors[j], alpha=0.10)

    ax.text(0.02, 0.98, fragment, transform=ax.transAxes,
            ha='left', va='top', fontsize=15, fontweight='bold',
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor='#bbb', alpha=0.9))
    ax.set_xlabel('Fragment attribution', fontsize=14)
    ax.set_ylabel('Density', fontsize=14)
    ax.legend(frameon=False, fontsize=13, loc='upper right')
    ax.grid(axis='y', alpha=0.2, linestyle=':')
    fig.tight_layout()
    _save(fig, 'panel_b_kde')


def panel_c():
    fig = plt.figure(figsize=(6.8, 6.8))
    ax = fig.add_subplot(111, projection='polar')

    labels = list(RADAR_DATA.keys())
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    series = {
        'qwen':     [RADAR_DATA[k][0] for k in labels],
        'qwen-qed': [RADAR_DATA[k][1] for k in labels],
        'qwen-unk': [RADAR_DATA[k][2] for k in labels],
    }

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(180 / n)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=13)
    ax.tick_params(axis='x', pad=14)

    all_vals = np.array(sum([list(v) for v in series.values()], []))
    r_max = min(1.02, all_vals.max() * 1.08 + 0.02)
    r_min = max(0.0, all_vals.min() - 0.05)
    ax.set_ylim(r_min, r_max)
    ticks = np.linspace(r_min, r_max, 4)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{v:.2f}' for v in ticks], fontsize=13, color='#666')

    for name, vals in series.items():
        v = vals + vals[:1]
        ax.plot(angles_closed, v, color=PALETTE_PROMPT[name], lw=2.0,
                marker='o', markersize=5, label=name)
        ax.fill(angles_closed, v, color=PALETTE_PROMPT[name], alpha=0.12)

    ax.grid(color='#cccccc', linestyle=':', linewidth=0.8, alpha=0.8)
    ax.spines['polar'].set_color('#bbbbbb')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2),
              frameon=False, fontsize=14, ncol=3)
    fig.tight_layout()
    _save(fig, 'panel_c_radar')


def main():
    _setup_style()
    # panel_a()
    # panel_b()
    panel_c()


if __name__ == '__main__':
    main()
