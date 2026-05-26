"""
简化版解耦分析 - 基于你的notebook方法

直接分析现有的SME数据，验证ECFP2环境分组是否能降低方差
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams['font.family'] = 'WenQuanYi Micro Hei'
OUTPUT_DIR = Path('./results')
FIGURE_DIR = Path('./figures')

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)


def analyze_property(property_name: str, data_dir: str = '../sme_data'):
    """分析单个性质的解耦效果"""

    print(f"\n{'='*80}")
    print(f"分析性质: {property_name}")
    print(f"{'='*80}")

    # 读取数据
    df = pd.read_csv(f'{data_dir}/sme_opt_detect_{property_name}.csv', on_bad_lines='skip')

    print(f"原始数据: {len(df)} 条")
    print(f"唯一分子: {df['smiles'].nunique()}")
    print(f"唯一片段: {df['sub_smi'].nunique()}")
    print(f"唯一环境: {df['env'].nunique()}")

    # 去重和过滤
    df.drop_duplicates(subset=['smiles', 'smask_idx'], inplace=True)
    df = df[df['smask_idx'] != '()']
    df = df[df['env'].notna()]  # 移除没有环境的行

    # 按环境分组
    grouped = df.groupby('env')
    group_sizes = grouped.size()
    valid_groups = group_sizes[group_sizes >= 2].index
    filtered_df = df[df['env'].isin(valid_groups)]

    print(f"有效环境 (≥2个分子): {len(valid_groups)}")

    # 聚合数据
    result = filtered_df.groupby(['env', 'sub_smi']).agg(
        attris=('attri_mean', list),
        attri_per_atom=('attri_per_atom', list),
        sub_atom_num=('sub_atom_num', 'first'),
        sub_connect_num=('sub_connect_num', 'first'),
    ).reset_index()

    result['attri_mean'] = result['attris'].apply(lambda x: np.mean(x))
    result['attri_std'] = result['attris'].apply(lambda x: np.std(x))
    result['mol_num'] = result['attris'].apply(lambda x: len(x))

    # 只保留连接数 ≤ 2 的片段
    result = result[result['sub_connect_num'] <= 2]

    print(f"聚合后的环境-片段组合: {len(result)}")

    # 获取top片段
    top_fragments = df['sub_smi'].value_counts().head(20).index.tolist()

    # 分析每个片段的解耦效果
    fragment_results = []

    for frag in top_fragments:
        # 原始分布（不分组）
        frag_original = df[df['sub_smi'] == frag]
        if len(frag_original) < 10:
            continue

        original_std = frag_original['attri_mean'].std()

        # 分组后的分布
        frag_grouped = result[result['sub_smi'] == frag]
        if len(frag_grouped) < 2:
            continue

        # 计算加权平均标准差
        total_mols = frag_grouped['mol_num'].sum()
        if total_mols == 0:
            continue

        weighted_std = (frag_grouped['attri_std'] * frag_grouped['mol_num']).sum() / total_mols

        # 方差降低百分比
        if original_std > 0:
            var_reduction = (1 - weighted_std / original_std) * 100
        else:
            var_reduction = 0

        # 有多少组的std低于原始std
        num_lower = (frag_grouped['attri_std'] < original_std).sum()
        num_total = len(frag_grouped)

        fragment_results.append({
            'property': property_name,
            'fragment': frag,
            'n_molecules': len(frag_original),
            'n_groups': num_total,
            'original_std': original_std,
            'grouped_std': weighted_std,
            'variance_reduction': var_reduction,
            'num_groups_lower_std': num_lower,
            'fraction_lower': num_lower / num_total if num_total > 0 else 0,
        })

    results_df = pd.DataFrame(fragment_results)

    if len(results_df) > 0:
        print(f"\n分析了 {len(results_df)} 个片段")
        print(f"平均方差降低: {results_df['variance_reduction'].mean():.2f}%")
        print(f"中位数方差降低: {results_df['variance_reduction'].median():.2f}%")
        print(f"方差降低>0的比例: {(results_df['variance_reduction'] > 0).mean()*100:.1f}%")
        print(f"平均分组数: {results_df['n_groups'].mean():.1f}")
        print(f"平均有更低std的组的比例: {results_df['fraction_lower'].mean():.2f}")

        # 显示top 10片段
        print(f"\nTop 10 片段按方差降低排序:")
        top10 = results_df.nlargest(10, 'variance_reduction')
        for idx, row in top10.iterrows():
            print(f"  {row['fragment']:<20} 方差降低: {row['variance_reduction']:>6.1f}%  "
                  f"分组数: {row['n_groups']:>4}  分子数: {row['n_molecules']:>6}")

    return results_df


def visualize_results(all_results: pd.DataFrame):
    """可视化所有结果"""

    if len(all_results) == 0:
        print("没有数据可视化")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 按性质的方差降低
    ax = axes[0, 0]
    property_stats = all_results.groupby('property')['variance_reduction'].agg(['mean', 'median'])
    property_stats.plot(kind='bar', ax=ax, rot=45)
    ax.set_title('方差降低 by 性质', fontsize=14, fontweight='bold')
    ax.set_ylabel('方差降低 (%)')
    ax.legend(['均值', '中位数'])
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)

    # 2. 方差降低分布
    ax = axes[0, 1]
    for prop in all_results['property'].unique():
        prop_data = all_results[all_results['property'] == prop]['variance_reduction']
        ax.hist(prop_data, alpha=0.5, label=prop, bins=30)
    ax.set_xlabel('方差降低 (%)')
    ax.set_ylabel('频数')
    ax.set_title('方差降低分布', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)

    # 3. 原始std vs 分组后std
    ax = axes[0, 2]
    for prop in all_results['property'].unique():
        prop_data = all_results[all_results['property'] == prop]
        ax.scatter(prop_data['original_std'], prop_data['grouped_std'],
                  alpha=0.5, label=prop, s=30)
    max_val = max(all_results['original_std'].max(), all_results['grouped_std'].max())
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='y=x')
    ax.set_xlabel('原始 STD')
    ax.set_ylabel('分组后 STD')
    ax.set_title('原始 vs 分组后标准差', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 4. 分组数 vs 方差降低
    ax = axes[1, 0]
    for prop in all_results['property'].unique():
        prop_data = all_results[all_results['property'] == prop]
        ax.scatter(prop_data['n_groups'], prop_data['variance_reduction'],
                  alpha=0.5, label=prop, s=30)
    ax.set_xlabel('分组数')
    ax.set_ylabel('方差降低 (%)')
    ax.set_title('分组数 vs 方差降低', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)

    # 5. 有更低std的组的比例
    ax = axes[1, 1]
    property_frac = all_results.groupby('property')['fraction_lower'].mean()
    property_frac.plot(kind='bar', ax=ax, rot=45, color='coral')
    ax.set_title('有更低STD的组的平均比例', fontsize=14, fontweight='bold')
    ax.set_ylabel('比例')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)

    # 6. 箱线图：方差降低 by 性质
    ax = axes[1, 2]
    data_for_box = [all_results[all_results['property'] == prop]['variance_reduction'].values
                    for prop in all_results['property'].unique()]
    ax.boxplot(data_for_box, labels=all_results['property'].unique())
    ax.set_ylabel('方差降低 (%)')
    ax.set_title('方差降低箱线图', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'decoupling_summary.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n保存图表到: {FIGURE_DIR / 'decoupling_summary.png'}")


def main():
    """主函数"""

    print("="*80)
    print("片段贡献解耦分析 - 基于ECFP2环境分组")
    print("="*80)

    # 要分析的性质
    properties = ['BBBP', 'ESOL', 'hERG', 'lipop', 'Mutagenicity']

    all_results = []

    for prop in properties:
        try:
            results = analyze_property(prop)
            if len(results) > 0:
                all_results.append(results)
        except Exception as e:
            print(f"处理 {prop} 时出错: {e}")
            import traceback
            traceback.print_exc()

    if len(all_results) == 0:
        print("\n没有生成结果！")
        return

    # 合并所有结果
    combined_df = pd.concat(all_results, ignore_index=True)

    # 保存结果
    output_file = OUTPUT_DIR / 'decoupling_results.csv'
    combined_df.to_csv(output_file, index=False)
    print(f"\n保存结果到: {output_file}")

    # 总体统计
    print(f"\n{'='*80}")
    print("总体统计")
    print(f"{'='*80}")
    print(f"分析的性质数: {combined_df['property'].nunique()}")
    print(f"分析的片段数: {len(combined_df)}")
    print(f"总分子数: {combined_df['n_molecules'].sum()}")
    print(f"\n平均方差降低: {combined_df['variance_reduction'].mean():.2f}%")
    print(f"中位数方差降低: {combined_df['variance_reduction'].median():.2f}%")
    print(f"方差降低>0的比例: {(combined_df['variance_reduction'] > 0).mean()*100:.1f}%")
    print(f"方差降低>10%的比例: {(combined_df['variance_reduction'] > 10).mean()*100:.1f}%")
    print(f"方差降低>20%的比例: {(combined_df['variance_reduction'] > 20).mean()*100:.1f}%")

    # 按性质统计
    print(f"\n按性质统计:")
    print(combined_df.groupby('property').agg({
        'variance_reduction': ['mean', 'median', 'std'],
        'n_groups': 'mean',
        'fraction_lower': 'mean',
    }).round(2))

    # 可视化
    print(f"\n生成可视化...")
    visualize_results(combined_df)

    print(f"\n{'='*80}")
    print("分析完成！")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
