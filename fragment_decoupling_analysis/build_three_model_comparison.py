"""
Three-model fragment decoupling comparison: SME(RGCN) vs Uni-Mol vs ChemBERTa.

Computes SME variance-reduction metrics from sme_opt_detect_*.csv using the same
methodology as the UniMol/ChemBERTa pipeline (group by ECFP2 env, weighted std).
Then produces a publication-quality figure + data tables.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

ROOT = Path('/data/qingczhang/molecule/SME')
RESULTS = ROOT / 'fragment_decoupling_analysis' / 'results'
FIG_DIR = ROOT / 'fragment_decoupling_analysis' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Property name mapping: SME csv → canonical name shared with UniMol/ChemBERTa
SME_PROPS = {
    'ESOL': 'ESOL',
    'lipop': 'Lipophilicity',
    'BBBP': 'BBBP',
    'hERG': 'hERG',
    'Mutagenicity': 'Mutagenicity',
}

# Use the same 30 fragments analyzed for UniMol/ChemBERTa
TARGET_FRAGS = sorted(set(pd.read_csv(RESULTS / 'unimol_all_decoupling.csv')['fragment']))


def _load_sme_attribs(prop_csv: str, fragment: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / 'sme_data' / f'sme_opt_detect_{prop_csv}.csv')
    df = df.drop_duplicates(subset=['smiles', 'smask_idx'])
    df = df[df['smask_idx'] != '()']
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == fragment][['attri_mean', 'env']].copy()


def _load_attrib_csv(path: Path, fragment: str) -> pd.DataFrame:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])
    return df[df['sub_smi'] == fragment][['attri_mean', 'env']].copy()


def compute_sme_decoupling(prop_csv: str, canonical_name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / 'sme_data' / f'sme_opt_detect_{prop_csv}.csv')
    df = df.drop_duplicates(subset=['smiles', 'smask_idx'])
    df = df[df['smask_idx'] != '()'].copy()
    df = df.dropna(subset=['env', 'sub_smi', 'attri_mean'])

    # Restrict to fragments in TARGET_FRAGS
    df = df[df['sub_smi'].isin(TARGET_FRAGS)]

    # Per-(env, fragment) groups with at least 2 molecules
    grouped = df.groupby(['env', 'sub_smi'])['attri_mean'].agg(list).reset_index()
    grouped['n'] = grouped['attri_mean'].apply(len)
    grouped['std'] = grouped['attri_mean'].apply(lambda xs: np.std(xs, ddof=0))
    grouped = grouped[grouped['n'] >= 2]

    rows = []
    for frag in TARGET_FRAGS:
        frag_data = df[df['sub_smi'] == frag]
        if len(frag_data) < 10:
            continue
        original_std = frag_data['attri_mean'].std(ddof=0)
        gf = grouped[grouped['sub_smi'] == frag]
        if len(gf) < 2 or original_std <= 0:
            continue
        total = gf['n'].sum()
        weighted_std = (gf['std'] * gf['n']).sum() / total
        vr = (1 - weighted_std / original_std) * 100
        frac_lower = (gf['std'] < original_std).sum() / len(gf)
        rows.append(dict(
            model='SME (RGCN)',
            property=canonical_name,
            fragment=frag,
            n_molecules=len(frag_data),
            n_groups=len(gf),
            original_std=original_std,
            grouped_std=weighted_std,
            variance_reduction=vr,
            fraction_lower=frac_lower,
        ))
    return pd.DataFrame(rows)


def main():
    sme_dfs = []
    for csv_name, canonical in SME_PROPS.items():
        d = compute_sme_decoupling(csv_name, canonical)
        print(f'SME {canonical}: {len(d)} fragments, mean VR={d["variance_reduction"].mean():.2f}%')
        sme_dfs.append(d)
    sme_all = pd.concat(sme_dfs, ignore_index=True)
    sme_all.to_csv(RESULTS / 'sme_all_decoupling.csv', index=False)

    unimol = pd.read_csv(RESULTS / 'unimol_all_decoupling.csv')
    chemberta = pd.read_csv(RESULTS / 'chemberta_all_decoupling.csv')
    unimol['model'] = 'Uni-Mol'
    chemberta['model'] = 'ChemBERTa'

    combined = pd.concat([sme_all, unimol, chemberta], ignore_index=True)
    combined.to_csv(RESULTS / 'three_model_decoupling.csv', index=False)

    build_summary_table(combined)
    make_figure(combined)


def build_summary_table(combined: pd.DataFrame):
    summary = combined.groupby(['model', 'property']).agg(
        mean_VR=('variance_reduction', 'mean'),
        median_VR=('variance_reduction', 'median'),
        frac_positive=('variance_reduction', lambda x: (x > 0).mean()),
        n_pairs=('variance_reduction', 'size'),
    ).reset_index()
    summary['mean_VR'] = summary['mean_VR'].round(2)
    summary['median_VR'] = summary['median_VR'].round(2)
    summary['frac_positive'] = (summary['frac_positive'] * 100).round(1)

    pivot = summary.pivot(index='property', columns='model', values='mean_VR')
    cols_order = [c for c in ['SME (RGCN)', 'Uni-Mol', 'ChemBERTa'] if c in pivot.columns]
    pivot = pivot[cols_order]
    prop_order = ['ESOL', 'FreeSolv', 'Lipophilicity', 'BBBP', 'BACE', 'ClinTox', 'hERG', 'Mutagenicity']
    pivot = pivot.reindex([p for p in prop_order if p in pivot.index])
    pivot.to_csv(RESULTS / 'three_model_summary_table.csv')

    md_lines = ['# Three-Model Fragment Decoupling — Mean Variance Reduction (%)\n',
                '| Property | ' + ' | '.join(cols_order) + ' |',
                '|----------|' + '|'.join([':-------:'] * len(cols_order)) + '|']
    for prop, row in pivot.iterrows():
        cells = []
        for c in cols_order:
            v = row[c]
            cells.append(f'{v:.2f}' if not pd.isna(v) else '—')
        md_lines.append(f'| {prop} | ' + ' | '.join(cells) + ' |')
    md_lines.append('\n## Per-property full statistics\n')
    md_lines.append('| Model | Property | Mean VR % | Median VR % | % Positive | # Frag Pairs |')
    md_lines.append('|---|---|---:|---:|---:|---:|')
    for _, r in summary.iterrows():
        md_lines.append(
            f"| {r['model']} | {r['property']} | {r['mean_VR']:.2f} | {r['median_VR']:.2f} | "
            f"{r['frac_positive']:.1f}% | {int(r['n_pairs'])} |")
    (RESULTS / 'three_model_summary_table.md').write_text('\n'.join(md_lines))
    print('\n', '\n'.join(md_lines[:20]))


def make_figure(combined: pd.DataFrame):
    sns.set_theme(context='paper', style='white', font_scale=1.15)
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 1.0,
        'axes.titleweight': 'semibold',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })

    palette = {'SME (RGCN)': '#2E86AB',
               'Uni-Mol':    '#E07B39',
               'ChemBERTa':  '#5C8A50'}
    model_order = ['SME (RGCN)', 'Uni-Mol', 'ChemBERTa']

    fig = plt.figure(figsize=(13.5, 13.4), constrained_layout=False)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.05, 1.0],
                          hspace=0.62, wspace=0.30,
                          left=0.07, right=0.98, top=0.95, bottom=0.06)

    # ---------- (a) Grouped bars: per-property mean VR ---------- #
    ax_a = fig.add_subplot(gs[0, :2])
    common_props = ['ESOL', 'Lipophilicity', 'BBBP']
    plot_df = combined[combined['property'].isin(common_props)].copy()

    summary = (plot_df.groupby(['property', 'model'])['variance_reduction']
               .agg(['mean', 'std', 'count']).reset_index())
    summary['sem'] = summary['std'] / np.sqrt(summary['count'])
    summary['property'] = pd.Categorical(summary['property'],
                                         categories=common_props, ordered=True)
    summary['model'] = pd.Categorical(summary['model'],
                                      categories=model_order, ordered=True)
    summary = summary.sort_values(['property', 'model'])

    n_models = len(model_order)
    bar_w = 0.25
    x_base = np.arange(len(common_props))
    for i, model in enumerate(model_order):
        sub = summary[summary['model'] == model].sort_values('property')
        offsets = x_base + (i - (n_models - 1) / 2) * bar_w
        bars = ax_a.bar(offsets, sub['mean'], width=bar_w * 0.95,
                        yerr=sub['sem'], capsize=3,
                        color=palette[model], edgecolor='white', linewidth=0.8,
                        label=model, alpha=0.92,
                        error_kw=dict(elinewidth=1.0, ecolor='#444'))
        for bar, val in zip(bars, sub['mean']):
            ax_a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                      f'{val:.1f}', ha='center', va='bottom',
                      fontsize=8.5, color='#333')

    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels(common_props)
    ax_a.set_ylabel('Mean variance reduction (%)')
    ax_a.set_title('(a)  Cross-model decoupling on shared properties', loc='left')
    ax_a.legend(frameon=False, loc='upper right', ncol=3)
    ax_a.grid(axis='y', alpha=0.25, linestyle=':')
    ax_a.set_ylim(0, max(summary['mean'].max() * 1.25, 40))

    # ---------- (b) Box plot: distribution per model ---------- #
    ax_b = fig.add_subplot(gs[0, 2])
    box_df = combined[combined['property'].isin(common_props)]
    bp = sns.boxplot(data=box_df, x='model', y='variance_reduction',
                     order=model_order, palette=palette, ax=ax_b,
                     width=0.55, fliersize=0, linewidth=1.2,
                     boxprops=dict(alpha=0.85))
    sns.stripplot(data=box_df, x='model', y='variance_reduction', order=model_order,
                  color='#222', ax=ax_b, size=2.2, alpha=0.45, jitter=0.2)
    ax_b.set_xlabel('')
    ax_b.set_ylabel('Variance reduction (%)')
    ax_b.set_title('(b)  Per-fragment distribution', loc='left')
    ax_b.grid(axis='y', alpha=0.25, linestyle=':')
    for tick in ax_b.get_xticklabels():
        tick.set_rotation(15)

    # ---------- (c) Heatmap: fragment × model ---------- #
    ax_c = fig.add_subplot(gs[1, :2])
    avg_df = (combined[combined['property'].isin(common_props)]
              .groupby(['fragment', 'model'])['variance_reduction']
              .mean().reset_index())
    pivot_c = avg_df.pivot(index='fragment', columns='model', values='variance_reduction')
    pivot_c = pivot_c[[m for m in model_order if m in pivot_c.columns]]
    pivot_c = pivot_c.dropna()
    pivot_c['__order'] = pivot_c.mean(axis=1)
    pivot_c = pivot_c.sort_values('__order', ascending=False).drop(columns='__order')
    sns.heatmap(pivot_c, ax=ax_c, cmap='RdYlBu_r', annot=True, fmt='.0f',
                cbar_kws=dict(label='Variance reduction (%)', shrink=0.8),
                linewidths=0.4, linecolor='white', vmin=0,
                annot_kws=dict(size=8))
    ax_c.set_xlabel('')
    ax_c.set_ylabel('')
    ax_c.set_title('(c)  Per-fragment variance reduction (averaged over ESOL / Lipophilicity / BBBP)',
                   loc='left')
    for tick in ax_c.get_yticklabels():
        tick.set_fontsize(8.5)
        tick.set_family('monospace')

    # ---------- (d) Cross-model scatter: SME vs ChemBERTa, colored by Uni-Mol ---------- #
    ax_d = fig.add_subplot(gs[1, 2])
    pivot_full = (combined[combined['property'].isin(common_props)]
                  .groupby(['fragment', 'property', 'model'])['variance_reduction']
                  .mean().unstack('model').reset_index().dropna())
    sc = ax_d.scatter(pivot_full['SME (RGCN)'], pivot_full['ChemBERTa'],
                      c=pivot_full['Uni-Mol'], cmap='viridis',
                      s=42, edgecolor='white', linewidth=0.6, alpha=0.92)
    lim_lo = 0
    lim_hi = max(pivot_full[['SME (RGCN)', 'ChemBERTa', 'Uni-Mol']].max().max() + 5, 80)
    ax_d.plot([lim_lo, lim_hi], [lim_lo, lim_hi], '--', color='#888', linewidth=1, alpha=0.6)
    ax_d.set_xlim(lim_lo, lim_hi); ax_d.set_ylim(lim_lo, lim_hi)
    ax_d.set_xlabel('SME (RGCN) VR (%)')
    ax_d.set_ylabel('ChemBERTa VR (%)')
    ax_d.set_title('(d)  Cross-model agreement', loc='left')
    cb = plt.colorbar(sc, ax=ax_d, shrink=0.85, pad=0.02)
    cb.set_label('Uni-Mol VR (%)', fontsize=9)
    ax_d.grid(alpha=0.25, linestyle=':')

    # Pearson correlations annotation
    from scipy.stats import pearsonr
    r_su, _ = pearsonr(pivot_full['SME (RGCN)'], pivot_full['Uni-Mol'])
    r_sc, _ = pearsonr(pivot_full['SME (RGCN)'], pivot_full['ChemBERTa'])
    r_uc, _ = pearsonr(pivot_full['Uni-Mol'], pivot_full['ChemBERTa'])
    ax_d.text(0.04, 0.96,
              f'SME–UniMol  r={r_su:.2f}\nSME–ChemBERTa  r={r_sc:.2f}\nUniMol–ChemBERTa  r={r_uc:.2f}',
              transform=ax_d.transAxes, va='top', ha='left', fontsize=8.5,
              bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                        edgecolor='#bbb', alpha=0.92))

    # ---------- (e) SME-only multimodal → unimodal decoupling, 3 fragments ---------- #
    panel_e_frags = ['*N1CCOCC1', '*O', '*S*']
    target_prop = 'ESOL'
    panel_e_specs = [(frag, _load_sme_attribs('ESOL', frag)) for frag in panel_e_frags]

    for col_idx, (fragment, frag_df) in enumerate(panel_e_specs):
        ax_e = fig.add_subplot(gs[2, col_idx])
        if frag_df is None or len(frag_df) < 10:
            ax_e.text(0.5, 0.5, f'No data for {fragment}',
                      ha='center', va='center', transform=ax_e.transAxes)
            continue

        all_attris = frag_df['attri_mean'].values
        from scipy.stats import gaussian_kde
        x_lo = np.quantile(all_attris, 0.005)
        x_hi = np.quantile(all_attris, 0.995)
        pad = (x_hi - x_lo) * 0.08
        x_grid = np.linspace(x_lo - pad, x_hi + pad, 400)

        ax_e.hist(all_attris, bins=40, range=(x_lo - pad, x_hi + pad),
                  density=True, color='#cccccc', alpha=0.55,
                  edgecolor='white', linewidth=0.4, label=f'All (n={len(all_attris)})')
        try:
            kde_all = gaussian_kde(all_attris)
            ax_e.plot(x_grid, kde_all(x_grid), color='#444', lw=1.6, alpha=0.9)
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
                ax_e.plot(x_grid, kde(x_grid), color=env_colors[j], lw=2.0,
                          label=f'env{j+1} (n={len(sub)})')
                ax_e.fill_between(x_grid, 0, kde(x_grid),
                                  color=env_colors[j], alpha=0.10)
            except Exception:
                continue

        ax_e.set_xlabel('Fragment attribution')
        if col_idx == 0:
            ax_e.set_ylabel('Density')
        ax_e.text(0.02, 0.98, fragment, transform=ax_e.transAxes,
                  ha='left', va='top', fontsize=11, fontweight='bold',
                  family='monospace', color='#222',
                  bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                            edgecolor='#bbb', alpha=0.9))
        ax_e.legend(frameon=False, fontsize=8, loc='upper right')
        ax_e.grid(axis='y', alpha=0.2, linestyle=':')

    bbox = gs[2, :].get_position(fig)
    fig.text(bbox.x0, bbox.y1 + 0.030,
             f'(e)  Multimodal → unimodal decoupling on {target_prop} '
             f'(SME attributions, top-4 ECFP2 environments per fragment)',
             fontsize=11.5, fontweight='semibold', ha='left')

    fig.suptitle('Fragment contribution decoupling is a model-agnostic chemical phenomenon',
                 fontsize=14, fontweight='bold', y=0.995)

    out_pdf = FIG_DIR / 'three_model_decoupling.pdf'
    out_png = FIG_DIR / 'three_model_decoupling.png'
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figure to {out_pdf} and {out_png}')


if __name__ == '__main__':
    main()
