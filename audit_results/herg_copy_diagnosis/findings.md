# hERG copy diagnosis

Audited the ordinary Qwen checkpoint qwen+train_stage2_endtoend2, its actual training JSON array, single_opt_test.json, and user-exported generated_df.json. No training or evaluation code was changed.

## Generated outputs

| Property | Retained outputs | Exact string copies | Canonical molecular copies | Morgan Tanimoto = 1 |
|---|---:|---:|---:|---:|
| ESOL | 532 | 64 | 64 | 64 |
| BBBP | 355 | 45 | 45 | 46 |
| hERG | 1639 | 722 | 722 | 729 |
| lipop | 1652 | 120 | 120 | 121 |
| Mutagenicity | 6127 | 1187 | 1188 | 1210 |

hERG exact string copying is 44.05% of retained outputs and 43.63% of all 1655 original inputs. Thus filtering and fingerprint identity do not explain the observed high copy rate. Of its other seven fingerprint-identical pairs, six share the same constitutional structure after removing stereochemistry; one changes alkyl-chain length without changing the set of radius-2 fingerprint environments.

## Training audit

All 158639 input/target pairs parse in RDKit. Zero pairs have identical canonical isomeric SMILES. hERG has 31218 training pairs, seven with Morgan Tanimoto = 1, six sharing the same structure without stereochemistry. Median training-pair Tanimoto: ESOL .493, BBBP .543, hERG .558, lipop .522, Mutagenicity .600. Thus hERG is not uniquely trained on nearly unchanged molecules.

Every hERG training pair matches a first-to-last pair in filtered_hERG_lower.pickle. Recorded source minus target predictor score is at least .200004 and median .393354. These are stored upstream predictions, not newly verified property scores. hERG exact source-string overlap with its test set is only 4/1655.

The saved training log confirms the checkpoint used ../sme_data/train_stage2_endtoend.json, base ../models/qwen/qwen, three epochs, learning rate 2e-5, batch size 16. AutoTokenizer loads Qwen2TokenizerFast. Training supervises every response token equally and masks the instruction. The longest combined instruction/output is only 360 characters (hERG 294), so the hard-coded 2048-token truncation does not plausibly account for this behavior.

## Existing source predictor values

Matched all retained generated inputs to the single-task rows in repos/Prompt-MolOpt/result/Prompt_MolOpt_ADMET_result_all_pred.csv. All 722 exact hERG copies have source hERG scores >= .5. Median score is .763 for copied inputs and .767 for edited inputs. This rules out copying only already-successful inputs and shows no substantial median source-score difference between groups.

## Interpretation and limits

The observation is real generation-time copying, not direct replication of unchanged training labels or an artifact of similarity scoring. A plausible mechanism is a copy-biased conditional model under full-response next-token training and greedy decoding: most molecular output tokens overlap the input, and the model may predict the unchanged continuation even when each complete training target differs. The audit alone cannot identify why hERG is more affected or establish this mechanism causally.

Useful next controls: compare the same hERG prompts across saved checkpoints; compare greedy output with several stochastic samples; switch only the property instruction for the same molecule; and compare teacher-forced loss for the unchanged answer versus a known valid edited answer. Preserve raw generations and failure reasons when repeating evaluation. The reported sims == 1 statistic measures fingerprint identity, not optimization accuracy.
