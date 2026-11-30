# Equation 1：实现核查、正文修改与审稿回复草稿

## 1. 核查结论

以 `run_topk_findenv.py` 和 `results/topk_shuffle_null_both_findenv.csv` 为准。
已重新计算 radius-2 环境并从缓存归因恢复原来的 20 次 permutation，全部
5,100 个 cell 的 real VR 和 null 均值与原 CSV 一致，绝对误差不超过 1e-9。
未重新训练模型，未重新计算预测，未修改原始结果文件。

- grouped SD 实际是 **按 occurrence 数加权的组内 SD 算术平均**，不是通常意义的 pooled SD。应改名为 “size-weighted mean within-environment standard deviation”。
- canonical 脚本的组内 SD 和 overall SD 都用 `ddof=0`。部分旧脚本用 pandas `.std()`，overall SD 为 `ddof=1`；不要混用新旧结果或用旧脚本定义解释 canonical 表格。
- singleton 不进入 grouped SD 及其权重分母，但仍进入 original SD 和 permutation 候选值。不能写成 “singletons were removed from the analysis”。
- size=2、3 的组直接保留，没有 shrinkage 或特殊修正。每个 fragment/property/model cell 至少有 5 条 occurrence、至少 2 个 size≥2 的环境组、overall SD>0。
- shuffle 在同一个 model/property/fragment cell 内打乱所有 attribution，环境标签固定，**所有 bin 的大小精确保留**，包括 singleton bins；原组过滤条件也不变。
- 每个 cell 有 20 次独立抽取的随机 permutation；每个模型的随机数生成器均从 NumPy `default_rng(0)` 开始。因此不能进一步声称两个模型的随机序列彼此独立。
- 表中汇总值是各 K 下所有合格 (property, fragment) cells 的等权平均，不按 occurrence 数再次加权。
- `n_mol` 列实际计数是 occurrence 行数，不保证同一 cell 内是互异 host molecules。若补 molecule bootstrap，应按 host molecule 联合重采样，不能把 occurrence 当独立分子。

## 2. 已补出的 shuffle 波动

下表 mean±SD 是先在每次 shuffle 中对 cells 等权平均，再计算 20 次平均 gap 的样本 SD (`ddof=1`)。单位均为 pp。
cell SD 中位数另外展示单个 cell 的 permutation 波动，避免把大量 cell 平均后的稳定性误解为每个 fragment 都稳定。

| Model | Top K | Cells | Mean Δ ± shuffle SD | Δ 的 Monte Carlo SE | Cell shuffle SD 中位数 |
|---|---:|---:|---:|---:|---:|
| Uni-Mol | 30 | 180 | 8.228 ± 0.091 | 0.020 | 0.787 |
| Uni-Mol | 100 | 594 | 8.625 ± 0.174 | 0.039 | 2.835 |
| Uni-Mol | 300 | 1776 | 9.203 ± 0.252 | 0.056 | 8.536 |
| ChemBERTa | 30 | 180 | 8.416 ± 0.170 | 0.038 | 0.980 |
| ChemBERTa | 100 | 594 | 8.927 ± 0.168 | 0.037 | 3.004 |
| ChemBERTa | 300 | 1776 | 9.875 ± 0.301 | 0.067 | 8.810 |

这支持“固定分子集合上的汇总 excess SD reduction 对 permutation 抽样稳定”。
它不衡量更换 molecule pool、训练 seed 或属性任务后的不确定性，也不能作为这些不确定性的 95% CI。
这里的 20 次是每个 cell 的 20 次 permutation；第 b 个汇总 replicate 取每个 cell 的第 b 次 permutation，再等权平均。

相关文件：

- `results/reviewer_vr_audit/shuffle_draws.csv`：每个 cell 每次 shuffle 的 VR 和 gap。
- `results/reviewer_vr_audit/cells.csv`：cell SD、singleton 和小组计数。
- `results/reviewer_vr_audit/aggregate_draws.csv`：汇总层面的 20 次结果。
- `results/reviewer_vr_audit/summary.csv`：上表的原始数值。
- `audit_vr_shuffle_variability.py`：可复现脚本；运行方法见 README。

## 3. Equation 1 后建议补充的英文正文

下面保留原统计量，明确其计算方法；不用经典 pooled variance 公式替代，否则必须重算所有表。
正文空间不足时可把完整定义放附录，在 Equation 1 后给出 weighted mean 公式并引用附录。

```latex
For each fragment type $g$ and each property predictor, let
$a_1,\ldots,a_{N_g}$ denote all eligible attribution occurrences.
Let $I_{ge}=\{i:e_r(g;x_i)=e\}$, $n_{ge}=|I_{ge}|$, and
$\mathcal E_g^{(2)}=\{e:n_{ge}\ge2\}$.
With $\bar a_g=N_g^{-1}\sum_i a_i$ and
$\bar a_{ge}=n_{ge}^{-1}\sum_{i\in I_{ge}}a_i$, we compute
\begin{align}
\sigma_{\mathrm{original}}(g)
&=\left[\frac{1}{N_g}\sum_{i=1}^{N_g}
  (a_i-\bar a_g)^2\right]^{1/2},\\
s_{ge}
&=\left[\frac{1}{n_{ge}}\sum_{i\in I_{ge}}
  (a_i-\bar a_{ge})^2\right]^{1/2},\\
\sigma_{\mathrm{grouped}}(g)
&=\frac{\sum_{e\in\mathcal E_g^{(2)}} n_{ge}s_{ge}}
        {\sum_{e\in\mathcal E_g^{(2)}} n_{ge}}.
\end{align}
Thus, $\sigma_{\mathrm{grouped}}$ is the size-weighted arithmetic
mean of within-environment standard deviations. Both standard
deviations use population normalization (\texttt{ddof}=0).
Singleton environments are excluded from this weighted mean and
its weight normalization, but their occurrences remain in
$\sigma_{\mathrm{original}}$. Groups of size two or three are
retained without shrinkage. We report a cell only when $N_g\ge5$,
$|\mathcal E_g^{(2)}|\ge2$, and
$\sigma_{\mathrm{original}}(g)>0$.
The statistic in Equation~1 measures relative standard-deviation
reduction; it is not a fraction of variance explained.
```

与 Equation 1 相邻的 “variance reduction” 建议改为 “relative standard-deviation reduction (VR)”
（若保留 VR 缩写，明确是沿用指标名称）。百分数表报告 100×VR，Δ 用 pp。
positive VR 只说明这个经验统计量为正；随机分组也可能产生 positive VR，因此上下文关联的论据应落在与匹配 shuffle 的比较。

## 4. Shuffled control 和结果段落建议替换稿

```latex
For the shuffled control, we hold every environment label fixed
and randomly permute attribution values among all occurrences
within each (model, property, fragment) cell, including occurrences
in singleton environments. This preserves the exact sizes of all
environment bins and the set of bins eligible for the grouped
statistic. We draw $B=20$ independent permutations per cell using
NumPy's \texttt{default\_rng}, initialized with seed 0 for each
model, and apply the same statistic and filtering rules to every
permutation. We define
\[
\Delta_c=100\left[\mathrm{VR}_c-
  \frac{1}{B}\sum_{b=1}^B\mathrm{VR}^{(b)}_{c,\mathrm{shuf}}\right]
\]
in percentage points, where $c$ indexes an eligible
(property, fragment) cell for a fixed model and top-$K$ setting.
Headline values are unweighted means over these cells.
For each permutation replicate $b$, we also compute the
cell-averaged gap and report its sample standard deviation across
the 20 replicates. This quantifies permutation variability on the
fixed molecule collection; it does not quantify uncertainty from
resampling molecules or retraining the predictors.

Across the six model/top-$K$ settings at $r=2$, context grouping
achieves a mean excess standard-deviation reduction of
8.23--9.87 percentage points relative to the matched shuffled
control. The standard deviation of the cell-averaged gap across
permutation replicates ranges from 0.09 to 0.30 percentage points
(Appendix Table~\ref{tab:vr-main}).
```

## 5. 可采用的英文审稿回复

以下为修改正文和附录后使用的回复草稿；本次只整理了建议稿及补充分析，没有直接修改论文 tex。

> Thank you for pointing out this ambiguity. Our implementation uses a size-weighted arithmetic mean of within-environment standard deviations, rather than the classical pooled standard deviation. We have replaced “pooled” with this precise description and added the full formulas and normalization to the manuscript. Specifically, each environment SD uses divisor n_e, and its weight is n_e divided by the total number of occurrences in non-singleton environments. Singleton environments are omitted from the weighted mean and its weight normalization, but their occurrences remain in the overall SD. Groups of size two or three are retained without shrinkage. We require at least five occurrences, at least two non-singleton environments, and nonzero overall SD for each reported cell.
>
> We have also clarified that the shuffled control permutes attribution values within each model/property/fragment cell while keeping environment labels fixed. It therefore preserves every environment bin size exactly, including singleton bins, and uses the same eligibility rules as the real calculation. We perform 20 independent permutation draws per cell, with a NumPy generator initialized at seed 0 for each model.
>
> To report permutation variability, we recovered all 20 draws from the cached attributions and reproduced all 5,100 original cell-level real VR and mean shuffled VR values to absolute tolerance 1e-9. For each draw, we average the real-minus-shuffled gap equally over eligible cells. For top-K = 30, 100, and 300, respectively, the mean gaps ± standard deviations across these permutation replicates are 8.23 ± 0.09, 8.62 ± 0.17, and 9.20 ± 0.25 pp for Uni-Mol, and 8.42 ± 0.17, 8.93 ± 0.17, and 9.87 ± 0.30 pp for ChemBERTa. We now report these values in the appendix. These SDs measure permutation variability for the fixed molecule collection, rather than uncertainty across independently sampled molecule sets. We also revised the headline range to 8.23–9.87 pp and clarified that it describes aggregate settings, rather than every individual fragment.

## 6. 需要同步修正的位置与后续选择

- `paperwork/v2/sec/motivation.tex`：替换 pooled 解释，补定义、精确保留 bin sizes 和 B=20；“always ... 8–11” 改为汇总六设置 8.23–9.87 pp；“variance” 改为 SD reduction。
- `paperwork/v2/sec/appendix.tex`：主表增加 Δ 的 shuffle SD，caption 说明汇总权重与 SD 的含义。
- 主表 ChemBERTa K=100 当前是 Shuf=13.92%、Δ=8.88%，这来自单独 radius sweep 的随机抽样；canonical top-K 结果是 **13.87%、8.93 pp**。Real>Shuf=91.4% 也是 top-K 结果。主表应统一为 top-K 文件；radius 表可保留 13.92/8.88，但解释其采用单独 permutation draws。同样的 real/binning 不意味着有限次抽样的 null 均值字节一致。
- 原代码注释称 top-K 与 radius sweep 在 r=2 “byte-consistent”，实际只保证真实 VR 和环境定义一致；两个脚本消耗 RNG 的顺序不同。
- 不建议改成经典 pooled SD 却沿用旧数值。也不建议把 singleton 从 original SD 移除后声称只做了文字澄清；这会改变统计量，应另做 sensitivity analysis。
- 审稿人说 “across shuffles or sampled molecule sets”，本次补出的 shuffle variability 已直接回应其中一项。若进一步增强泛化证据，可按唯一 host molecule 做联合 bootstrap（所有 fragment occurrences 和各 property/model 共用 molecule 权重），固定 fragment vocabulary 并每次重算组资格、原始 SD 和匹配 null；应报告 cell 覆盖变化。这是额外分析，本次没有执行。
- 若审稿人特别担心 size=2/3，另做 min-group-size=3/5 sensitivity，且每个阈值重新匹配 shuffle；本次未执行，回复中不能写成已验证。
