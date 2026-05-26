"""
Two-panel motivation figure:
  A) Fragment decoupling: 4 SME fragments (multimodal→unimodal on ESOL).
  B) Radar of PMO tasks where qwen-qed and qwen-unk are competitive with or
     better than the standard qwen prompt — supporting the claim that the
     Qwen baseline lacks strong inductive bias for molecular optimisation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from scipy.stats import gaussian_kde

ROOT = Path('/data/qingczhang/molecule/SME')
FIG_DIR = ROOT / 'fragment_decoupling_analysis' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# -------- Panel A: SME fragment decoupling on ESOL -------- #
PANEL_A_FRAGS = ['*c1ccccc1*', '*O', '*S*', '*N*']

# -------- Panel B: PMO radar -------- #
# Tasks where qwen-qed OR qwen-unk are similar to (within ~0.02) or better than qwen
RADAR_DATA = {
    'celecoxib_redisc.':       (0.645, 0.705, 0.597),
    'median1':                  (0.307, 0.298, 0.311),
    'thioxithene_redisc.':      (0.531, 0.522, 0.556),
    'osimertinib_mpo':          (0.840, 0.834, 0.837),
    'ranolazine_mpo':           (0.728, 0.730, 0.762),
    'sitagliptin_mpo':          (0.585, 0.582, 0.621),
    'deco_hop':                 (0.684, 0.693, 0.722),
    'isomers_c7h8n2o2':         (0.959, 0.967, 0.917),
    'scaffold_hop':             (0.552, 0.552, 0.516),
    'drd2':                     (0.979, 0.973, 0.968),
    'qed':                      (0.941, 0.942, 0.941),
}

PALETTE = {
    'qwen':     '#3F6F9C',
    'qwen-qed': '#E07B39',
    'qwen-unk': '#5C8A50',
}


def _load_sme(prop, frag):
    df = pd.read_csv(ROOT / 'sme_data' / f'sme_opt_detect_{prop}.csv')
    df = df.drop_duplicates(subset=['smiles', 'smask_idx'])
    df = df[df['smask_idx'] != '()']
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == frag][['attri_mean', 'env']].copy()


def draw_decoupling(ax, frag_df, fragment):
    all_attris = frag_df['attri_mean'].values
    x_lo, x_hi = np.quantile(all_attris, 0.005), np.quantile(all_attris, 0.995)
    pad = (x_hi - x_lo) * 0.08
    x_grid = np.linspace(x_lo - pad, x_hi + pad, 400)

    ax.hist(all_attris, bins=40, range=(x_lo - pad, x_hi + pad),
            density=True, color='#cccccc', alpha=0.55,
            edgecolor='white', linewidth=0.4, label=f'All (n={len(all_attris)})')
    try:
        kde_all = gaussian_kde(all_attris)
        ax.plot(x_grid, kde_all(x_grid), color='#444', lw=1.5, alpha=0.9)
    except Exception:
        pass

    env_counts = frag_df.groupby('env').size().sort_values(ascending=False)
    env_counts = env_counts[env_counts >= 5]
    top_envs = env_counts.head(4).index.tolist()
    env_colors = ['#E63946', '#2A9D8F', '#F4A261', '#6A4C93']
    for j, env in enumerate(top_envs):
        sub = frag_df[frag_df['env'] == env]['attri_mean'].values
        if len(sub) < 5:
            continue
        try:
            kde = gaussian_kde(sub)
            ax.plot(x_grid, kde(x_grid), color=env_colors[j], lw=1.9,
                    label=f'env{j+1} (n={len(sub)})')
            ax.fill_between(x_grid, 0, kde(x_grid),
                            color=env_colors[j], alpha=0.10)
        except Exception:
            continue
    ax.text(0.02, 0.98, fragment, transform=ax.transAxes,
            ha='left', va='top', fontsize=10.5, fontweight='bold',
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor='#bbb', alpha=0.9))
    ax.legend(frameon=False, fontsize=7.5, loc='upper right')
    ax.grid(axis='y', alpha=0.2, linestyle=':')
    ax.set_xlabel('Fragment attribution', fontsize=9)


def draw_radar(ax, data):
    labels = list(data.keys())
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    series = {
        'qwen':     [data[k][0] for k in labels],
        'qwen-qed': [data[k][1] for k in labels],
        'qwen-unk': [data[k][2] for k in labels],
    }

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(180 / n)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8.5)

    # adaptive radial limits
    all_vals = np.array(sum([list(v) for v in series.values()], []))
    r_max = min(1.02, all_vals.max() * 1.08 + 0.02)
    r_min = max(0.0, all_vals.min() - 0.05)
    ax.set_ylim(r_min, r_max)
    ax.set_yticks(np.linspace(r_min, r_max, 4))
    ax.set_yticklabels([f'{v:.2f}' for v in np.linspace(r_min, r_max, 4)],
                       fontsize=7.5, color='#666')
    ax.tick_params(axis='x', pad=12)

    for name, vals in series.items():
        v = vals + vals[:1]
        ax.plot(angles_closed, v, color=PALETTE[name], lw=2.0,
                marker='o', markersize=4.5, label=name)
        ax.fill(angles_closed, v, color=PALETTE[name], alpha=0.10)

    ax.grid(color='#cccccc', linestyle=':', linewidth=0.8, alpha=0.8)
    ax.spines['polar'].set_color('#bbbbbb')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.18),
              frameon=False, fontsize=9.5, ncol=3)


def main():
    sns.set_theme(context='paper', style='white', font_scale=1.05)
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'semibold',
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })

    fig = plt.figure(figsize=(16, 8.6), constrained_layout=False)
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.20, 1.0],
                                wspace=0.28,
                                left=0.055, right=0.96, top=0.86, bottom=0.10)

    # ---------------- Panel A ---------------- #
    gs_a = gs_outer[0, 0].subgridspec(2, 2, hspace=0.40, wspace=0.22)
    a_axes = []
    for i, frag in enumerate(PANEL_A_FRAGS):
        r, c = i // 2, i % 2
        ax = fig.add_subplot(gs_a[r, c])
        a_axes.append(ax)
        frag_df = _load_sme('ESOL', frag)
        draw_decoupling(ax, frag_df, frag)
        if c == 0:
            ax.set_ylabel('Density', fontsize=9)

    # Panel header A
    bbox_a = gs_outer[0, 0].get_position(fig)
    fig.text(bbox_a.x0, bbox_a.y1 + 0.038,
             '(a)  Fragment contribution decouples by chemical environment',
             fontsize=12, fontweight='bold', ha='left')
    fig.text(bbox_a.x0, bbox_a.y1 + 0.012,
             'SME attributions on ESOL, top-4 ECFP2 environments',
             fontsize=9.5, color='#555', ha='left', style='italic')

    # ---------------- Panel B ---------------- #
    ax_b = fig.add_subplot(gs_outer[0, 1], projection='polar')
    draw_radar(ax_b, RADAR_DATA)
    bbox_b = gs_outer[0, 1].get_position(fig)
    fig.text(bbox_b.x0, bbox_b.y1 + 0.038,
             '(b)  Uninformative prompts match the standard prompt on PMO',
             fontsize=12, fontweight='bold', ha='left')
    fig.text(bbox_b.x0, bbox_b.y1 + 0.012,
             'Tasks where qwen-qed / qwen-unk are within ~0.02 of, or exceed, qwen',
             fontsize=9.5, color='#555', ha='left', style='italic')

    out_png = FIG_DIR / 'motivation_ab.png'
    out_pdf = FIG_DIR / 'motivation_ab.pdf'
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_png)


if __name__ == '__main__':
    main()
