# Three-Model Fragment Decoupling — Mean Variance Reduction (%)

| Property | SME (RGCN) | Uni-Mol | ChemBERTa |
|----------|:-------:|:-------:|:-------:|
| ESOL | 17.32 | 33.35 | 25.46 |
| FreeSolv | — | 27.72 | 27.06 |
| Lipophilicity | 19.01 | 35.82 | 29.03 |
| BBBP | 14.29 | 30.76 | 32.28 |
| BACE | — | 27.59 | 25.43 |
| ClinTox | — | 22.73 | 28.02 |
| hERG | 8.31 | — | — |
| Mutagenicity | 9.93 | — | — |

## Per-property full statistics

| Model | Property | Mean VR % | Median VR % | % Positive | # Frag Pairs |
|---|---|---:|---:|---:|---:|
| ChemBERTa | BACE | 25.43 | 22.63 | 100.0% | 30 |
| ChemBERTa | BBBP | 32.28 | 28.03 | 100.0% | 30 |
| ChemBERTa | ClinTox | 28.02 | 23.95 | 100.0% | 30 |
| ChemBERTa | ESOL | 25.46 | 24.26 | 100.0% | 30 |
| ChemBERTa | FreeSolv | 27.06 | 24.68 | 100.0% | 30 |
| ChemBERTa | Lipophilicity | 29.03 | 26.57 | 100.0% | 30 |
| SME (RGCN) | BBBP | 14.29 | 12.45 | 100.0% | 30 |
| SME (RGCN) | ESOL | 17.32 | 13.82 | 100.0% | 30 |
| SME (RGCN) | Lipophilicity | 19.01 | 13.05 | 100.0% | 30 |
| SME (RGCN) | Mutagenicity | 9.93 | 8.91 | 100.0% | 30 |
| SME (RGCN) | hERG | 8.31 | 8.26 | 100.0% | 30 |
| Uni-Mol | BACE | 27.59 | 28.26 | 100.0% | 30 |
| Uni-Mol | BBBP | 30.76 | 28.18 | 100.0% | 30 |
| Uni-Mol | ClinTox | 22.73 | 19.57 | 100.0% | 30 |
| Uni-Mol | ESOL | 33.35 | 31.54 | 100.0% | 30 |
| Uni-Mol | FreeSolv | 27.72 | 27.17 | 100.0% | 30 |
| Uni-Mol | Lipophilicity | 35.82 | 34.51 | 100.0% | 30 |