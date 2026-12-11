# CYP2C9 inhibition with a joint chemistry and GFS GIN+ ensemble

CHENG JIEFENG · Technical report · December 2026

## Model and fitting

The chemistry ensemble starts with a CatBoost classifier on 2,563 chemistry features. Its neighbor component retrieves the eight highest Morgan Tanimoto matches among that fit’s labeled training molecules. It uses similarity to the fourth power for the vote and includes the closest match in the combiner. The SVM uses a precomputed kernel averaged over Morgan, bond-path and atom-pair similarities and a molecular-property RBF. A standardized logistic head uses the fingerprint classifier’s log odds, the neighbor vote’s disagreement with the classifier, that disagreement multiplied by squared closest similarity, and the SVM margin. The head is trained on three-fold scaffold-separated out-of-fold scores.

For each seed, a GFS GIN+ model was trained from random initialization for 12 epochs using native MLX. The graph encoder uses atoms, bonds and exact walk features. The 80-dimensional pooled representations from epochs 8 and 12 are concatenated with the same 2,563 chemistry features. A separate 800-tree CatBoost classifier on the resulting 2,723 columns provides the joint probability. The final prediction is 0.80 times the chemistry ensemble probability plus 0.20 times the joint probability for the same seed. No external molecular checkpoint was used for this entry. [Joint protocol](evidence/PROTOCOL.md)

## Evaluation

The five default scaffold validation splits on the official development set used seeds 1–5. With the configurations fixed, each independent run fit on all 9,673 development molecules. The same 2,419 ordered TDC test compounds were scored for every run. They include 770 positives across 1,421 scaffolds. The original run checked that canonical molecule identities and scaffolds did not overlap development. It verified all test row identities against the official table and froze the fitted models and predictions before scoring this comparison. A fresh process reproduced all 12,095 final probabilities exactly.

The reported statistic uses PyTDC 1.1.15 `admet_group.evaluate_many`, which rounds the individual AUPRC scores to three decimals before summarizing. For full-precision scores, scikit-learn average precision and a tie-aware independent implementation agreed. Earlier variants had already used this same official test before the joint blend was scored. The shape blend later reached the same displayed mean, with a paired raw gain of 0.000030. The final selection retains the joint GIN+ configuration. [Official score](evidence/test-result.json) · [Predictions lock](evidence/predictions-lock.json) · [Replay receipt](evidence/replay.json)
