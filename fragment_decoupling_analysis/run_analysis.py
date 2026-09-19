"""
Run decoupling analysis using existing SME attribution data and compare with
predictions from different pre-trained models.

Strategy:
1. Use existing SME attribution data as baseline (RGCN model)
2. For each pre-trained model, we'll analyze if the same decoupling pattern exists
3. Compare variance reduction across models to test if it's model-agnostic
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from scipy import stats
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
import json
from datetime import datetime


OUTPUT_DIR = Path('./results')
FIGURE_DIR = Path('./figures')
DATA_DIR = Path('./data')

# Create directories
OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


def analyze_multimodality(data: np.ndarray) -> Dict:
    """Analyze if a distribution is multimodal."""
    if len(data) < 3:
        return {'error': 'insufficient_data'}

    n = len(data)
    skew = stats.skew(data)
    kurt = stats.kurtosis(data)
    bc = (skew**2 + 1) / (kurt + 3 * (n-1)**2 / ((n-2)*(n-3)))

    # Detect modes using KDE
    try:
        kde = gaussian_kde(data)
        x_range = np.linspace(data.min(), data.max(), 200)
        density = kde(x_range)
        peaks, _ = find_peaks(density, prominence=0.01)
        n_modes = len(peaks)
    except:
        n_modes = 1

    return {
        'bimodality_coef': bc,
        'n_modes': n_modes,
        'kurtosis': kurt,
        'skewness': skew,
        'is_multimodal': bc > 0.555 or n_modes > 1
    }


def compute_decoupling_metrics(df: pd.DataFrame, property_name: str, model_name: str = 'RGCN') -> pd.DataFrame:
    """
    Compute decoupling metrics for a given property.

    Returns DataFrame with metrics for each fragment.
    """
    print(f"\nAnalyzing {model_name} on {property_name}...")

    # Check required columns
    required_cols = ['smiles', 'smask_idx', 'attri_mean', 'sub_smi', 'env']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"  Error: Missing required columns: {missing_cols}")
        return pd.DataFrame()

    # Preprocess
    df = df.copy()

    # Handle NaN values in env column
    df = df[df['env'].notna()]

    # Convert smask_idx to string if needed
    df['smask_idx'] = df['smask_idx'].astype(str)

    df.drop_duplicates(subset=['smiles', 'smask_idx'], inplace=True)
    df = df[df['smask_idx'] != '()']

    print(f"  Total data points: {len(df)}")
    print(f"  Unique molecules: {df['smiles'].nunique()}")
    print(f"  Unique fragments: {df['sub_smi'].nunique()}")
    print(f"  Unique environments: {df['env'].nunique()}")

    # Group by environment
    grouped = df.groupby('env')
    group_sizes = grouped.size()
    valid_groups = group_sizes[group_sizes >= 2].index
    filtered_df = df[df['env'].isin(valid_groups)]

    print(f"  Valid environments (≥2 molecules): {len(valid_groups)}")

    # Get top fragments
    top_fragments = df['sub_smi'].value_counts().head(50).index.tolist()

    results = []

    for frag in top_fragments:
        # Original data (without grouping)
        frag_data = df[df['sub_smi'] == frag]

        if len(frag_data) < 10:
            continue

        original_vals = frag_data['attri_mean'].values
        original_std = np.std(original_vals)
        original_multimodal = analyze_multimodality(original_vals)

        # Grouped data (by environment)
        grouped_frag = filtered_df[filtered_df['sub_smi'] == frag]
        grouped_by_env = grouped_frag.groupby('env')['attri_mean'].apply(list)
        grouped_by_env = grouped_by_env[grouped_by_env.apply(len) >= 2]

        if len(grouped_by_env) < 2:
            continue

        # Compute metrics for each group
        group_stds = []
        group_sizes = []
        group_multimodal = []

        for env, vals in grouped_by_env.items():
            vals_array = np.array(vals)
            group_stds.append(np.std(vals_array))
            group_sizes.append(len(vals_array))
            if len(vals_array) >= 3:
                group_multimodal.append(analyze_multimodality(vals_array))

        # Weighted average std
        weighted_std = np.average(group_stds, weights=group_sizes)

        # Variance reduction
        var_reduction = (1 - weighted_std / original_std) * 100 if original_std > 0 else 0

        # Multimodality metrics
        frac_unimodal = sum(1 for m in group_multimodal if not m.get('is_multimodal', True)) / len(group_multimodal) if group_multimodal else 0
        avg_bc = np.mean([m['bimodality_coef'] for m in group_multimodal]) if group_multimodal else original_multimodal['bimodality_coef']
        bc_reduction = (original_multimodal['bimodality_coef'] - avg_bc) / original_multimodal['bimodality_coef'] * 100 if original_multimodal['bimodality_coef'] > 0 else 0

        results.append({
            'model': model_name,
            'property': property_name,
            'fragment': frag,
            'n_molecules': len(frag_data),
            'n_groups': len(grouped_by_env),
            'original_std': original_std,
            'grouped_std': weighted_std,
            'variance_reduction': var_reduction,
            'original_is_multimodal': original_multimodal['is_multimodal'],
            'original_n_modes': original_multimodal['n_modes'],
            'original_bimodality': original_multimodal['bimodality_coef'],
            'grouped_bimodality': avg_bc,
            'bimodality_reduction': bc_reduction,
            'fraction_unimodal_groups': frac_unimodal,
        })

    results_df = pd.DataFrame(results)
    print(f"  Analyzed {len(results_df)} fragments")

    if len(results_df) > 0:
        print(f"  Mean variance reduction: {results_df['variance_reduction'].mean():.2f}%")
        print(f"  Median variance reduction: {results_df['variance_reduction']  .median():.2f}%")
        print(f"  Fraction originally multimodal: {results_df['original_is_multimodal'].mean():.2f}")

    return results_df


def analyze_all_available_properties(data_dir: str = '../sme_data') -> pd.DataFrame:
    """
    Analyze all available SME detection data files.
    """
    data_path = Path(data_dir)

    # Find all sme_opt_detect_*.csv files (exclude filtered files)
    detection_files = [f for f in data_path.glob('sme_opt_detect_*.csv')
                      if '_filtered' not in f.name]

    print(f"\nFound {len(detection_files)} detection files:")
    for f in detection_files:
        print(f"  - {f.name}")

    all_results = []

    for file_path in detection_files:
        # Extract property name from filename
        property_name = file_path.stem.replace('sme_opt_detect_', '')

        try:
            # Read CSV with proper handling of complex fields
            df = pd.read_csv(file_path, on_bad_lines='skip')

            # Check if this file has the right structure
            if 'attri_mean' not in df.columns or 'sub_smi' not in df.columns:
                print(f"  Skipping {property_name}: missing required columns")
                continue

            results = compute_decoupling_metrics(df, property_name, model_name='RGCN')

            if len(results) > 0:
                all_results.append(results)

        except Exception as e:
            print(f"  Error processing {property_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    if len(all_results) == 0:
        print("No results generated!")
        return pd.DataFrame()

    combined_df = pd.concat(all_results, ignore_index=True)
    return combined_df


def create_summary_visualizations(results_df: pd.DataFrame):
    """Create comprehensive visualizations."""

    if len(results_df) == 0:
        print("No data to visualize!")
        return

    # 1. Variance reduction by property
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes[0, 0]
    property_summary = results_df.groupby('property')['variance_reduction'].agg(['mean', 'median', 'std'])
    property_summary = property_summary.sort_values('mean', ascending=False)
    property_summary[['mean', 'median']].plot(kind='bar', ax=ax, rot=45)
    ax.set_title('Variance Reduction by Property', fontsize=14, fontweight='bold')
    ax.set_ylabel('Variance Reduction (%)', fontsize=12)
    ax.legend(['Mean', 'Median'])
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)

    # 2. Distribution of variance reduction
    ax = axes[0, 1]
    for prop in results_df['property'].unique():
        prop_data = results_df[results_df['property'] == prop]['variance_reduction']
        ax.hist(prop_data, alpha=0.5, label=prop, bins=30)
    ax.set_xlabel('Variance Reduction (%)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Variance Reduction', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)

    # 3. Bimodality reduction
    ax = axes[1, 0]
    property_bc = results_df.groupby('property')['bimodality_reduction'].mean().sort_values(ascending=False)
    property_bc.plot(kind='bar', ax=ax, rot=45, color='coral')
    ax.set_title('Bimodality Reduction by Property', fontsize=14, fontweight='bold')
    ax.set_ylabel('Bimodality Reduction (%)', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)

    # 4. Scatter: variance reduction vs number of groups
    ax = axes[1, 1]
    for prop in results_df['property'].unique():
        prop_data = results_df[results_df['property'] == prop]
        ax.scatter(prop_data['n_groups'], prop_data['variance_reduction'],
                  alpha=0.6, s=30, label=prop)
    ax.set_xlabel('Number of Environment Groups', fontsize=12)
    ax.set_ylabel('Variance Reduction (%)', fontsize=12)
    ax.set_title('Variance Reduction vs Number of Groups', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'summary_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved summary visualization to {FIGURE_DIR / 'summary_analysis.png'}")


def create_detailed_property_plots(results_df: pd.DataFrame):
    """Create detailed plots for each property."""

    properties = results_df['property'].unique()

    for prop in properties:
        prop_data = results_df[results_df['property'] == prop]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Top fragments by variance reduction
        ax = axes[0, 0]
        top_frags = prop_data.nlargest(15, 'variance_reduction')
        ax.barh(range(len(top_frags)), top_frags['variance_reduction'].values)
        ax.set_yticks(range(len(top_frags)))
        ax.set_yticklabels(top_frags['fragment'].values, fontsize=8)
        ax.set_xlabel('Variance Reduction (%)')
        ax.set_title(f'Top 15 Fragments by Variance Reduction\n{prop}')
        ax.grid(axis='x', alpha=0.3)

        # Original vs grouped std
        ax = axes[0, 1]
        ax.scatter(prop_data['original_std'], prop_data['grouped_std'], alpha=0.5)
        max_val = max(prop_data['original_std'].max(), prop_data['grouped_std'].max())
        ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='y=x')
        ax.set_xlabel('Original STD')
        ax.set_ylabel('Grouped STD')
        ax.set_title(f'Original vs Grouped Standard Deviation\n{prop}')
        ax.legend()
        ax.grid(alpha=0.3)

        # Multimodality analysis
        ax = axes[1, 0]
        multimodal_data = prop_data.groupby('original_is_multimodal')['variance_reduction'].mean()
        multimodal_data.plot(kind='bar', ax=ax, color=['green', 'orange'])
        ax.set_xticklabels(['Unimodal', 'Multimodal'], rotation=0)
        ax.set_ylabel('Mean Variance Reduction (%)')
        ax.set_title(f'Variance Reduction by Original Distribution Type\n{prop}')
        ax.grid(axis='y', alpha=0.3)

        # Number of molecules vs variance reduction
        ax = axes[1, 1]
        ax.scatter(prop_data['n_molecules'], prop_data['variance_reduction'], alpha=0.5)
        ax.set_xlabel('Number of Molecules')
        ax.set_ylabel('Variance Reduction (%)')
        ax.set_title(f'Sample Size vs Variance Reduction\n{prop}')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f'detailed_{prop}.png', dpi=300, bbox_inches='tight')
        plt.close()

    print(f"Saved detailed plots for {len(properties)} properties to {FIGURE_DIR}/")


def generate_report(results_df: pd.DataFrame):
    """Generate a comprehensive text report."""

    report_path = OUTPUT_DIR / 'analysis_report.txt'

    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("Fragment Contribution Decoupling Analysis Report\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")

        f.write("SUMMARY STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Total experiments: {len(results_df)}\n")
        f.write(f"Properties analyzed: {results_df['property'].nunique()}\n")
        f.write(f"Unique fragments: {results_df['fragment'].nunique()}\n")
        f.write(f"Total molecules: {results_df['n_molecules'].sum()}\n\n")

        f.write("VARIANCE REDUCTION\n")
        f.write("-"*80 + "\n")
        f.write(f"Overall mean: {results_df['variance_reduction'].mean():.2f}%\n")
        f.write(f"Overall median: {results_df['variance_reduction'].median():.2f}%\n")
        f.write(f"Overall std: {results_df['variance_reduction'].std():.2f}%\n")
        f.write(f"Positive reduction: {(results_df['variance_reduction'] > 0).sum()} / {len(results_df)} ({(results_df['variance_reduction'] > 0).mean()*100:.1f}%)\n\n")

        f.write("BY PROPERTY\n")
        f.write("-"*80 + "\n")
        property_stats = results_df.groupby('property').agg({
            'variance_reduction': ['mean', 'median', 'std', 'count'],
            'bimodality_reduction': 'mean',
            'original_is_multimodal': 'mean',
        }).round(2)
        f.write(property_stats.to_string())
        f.write("\n\n")

        f.write("STATISTICAL SIGNIFICANCE\n")
        f.write("-"*80 + "\n")
        for prop in results_df['property'].unique():
            prop_data = results_df[results_df['property'] == prop]['variance_reduction']
            t_stat, p_val = stats.ttest_1samp(prop_data, 0)
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            f.write(f"{prop:<20} t={t_stat:>7.2f}, p={p_val:.4f} {sig}\n")

    print(f"Saved report to {report_path}")


def main():
    """Main analysis pipeline."""

    print("="*80)
    print("Fragment Decoupling Analysis - Running on Available Data")
    print("="*80)

    # Analyze all available properties
    results_df = analyze_all_available_properties()

    if len(results_df) == 0:
        print("\nNo results generated. Please check your data files.")
        return

    # Save results
    results_path = OUTPUT_DIR / 'decoupling_metrics.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved detailed results to {results_path}")

    # Create visualizations
    print("\nGenerating visualizations...")
    create_summary_visualizations(results_df)
    create_detailed_property_plots(results_df)

    # Generate report
    print("\nGenerating report...")
    generate_report(results_df)

    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print(f"Figures saved to: {FIGURE_DIR}/")
    print("\nKey findings:")
    print(f"  - Analyzed {results_df['property'].nunique()} properties")
    print(f"  - Mean variance reduction: {results_df['variance_reduction'].mean():.2f}%")
    print(f"  - {(results_df['variance_reduction'] > 0).mean()*100:.1f}% of fragments show positive variance reduction")
    print(f"  - Mean bimodality reduction: {results_df['bimodality_reduction'].mean():.2f}%")


if __name__ == '__main__':
    main()
