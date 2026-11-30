# Result–Modification consistency (1,000-row sample)

Source: `whole_history.jsonl` (256,423 rows). Sampling was uniform without
replacement over JSONL row numbers with seed 42. MCS was not used.

| Measure | Count | Rate |
|---|---:|---:|
| Rows sampled | 1,000 | 100.0% |
| Complete `frag_src >> frag_tgt` | 996 | 99.6% |
| Old fragment found in source | 961 | 96.1% |
| Modification reconstructable | 960 | 96.0% of all rows; 96.4% of complete modifications |
| Reconstructed Result exactly matches target | 789 | 78.9% of all rows; 82.2% of reconstructable rows |
| Match after ignoring stereochemistry | 863 | 86.3% of all rows; 89.9% of reconstructable rows |

The primary consistency statistic should be the match among reconstructable
rows. Exact isomeric-SMILES comparison gives 82.2%; comparison after removing
stereochemistry gives 89.9%. The gap shows that a substantial part of the
apparent disagreement is stereochemical rather than a different 2D structure.

When every valid single-cut location is considered instead of reproducing the
program's first-match behavior, 811/1,000 (81.1%) match exactly and 888/1,000
(88.8%) match after ignoring stereochemistry.

## Oracle-score change (`score - src_score`)

| Group | n | Mean | Median | Improved |
|---|---:|---:|---:|---:|
| All sampled rows | 1,000 | -0.0883 | -0.0318 | 13.1% |
| Reconstructable | 960 | -0.0858 | -0.0311 | 13.1% |
| Exact match | 789 | -0.0840 | -0.0308 | 13.8% |
| Exact mismatch | 171 | -0.0944 | -0.0318 | 9.9% |
| Match ignoring stereochemistry | 863 | -0.0831 | -0.0306 | 13.8% |
| Mismatch ignoring stereochemistry | 97 | -0.1101 | -0.0334 | 7.2% |

The score delta is an optimization-performance statistic, not a consistency
test. It is useful as a secondary analysis: structurally consistent outputs in
this sample have a somewhat higher improvement rate than inconsistent outputs.

## Caveats

- `whole_history.jsonl` contains parsed, valid Results retained after the
  top-k filtering step, rather than every raw model generation.
- The estimates above are from 1,000 sampled rows, not the full file.
- Exact matching retains RDKit stereochemistry; the no-stereo statistic tests
  molecular connectivity while intentionally ignoring stereochemical errors.
