# A Chemical-Neighbor Ensemble for Binding Affinity Prediction on BindingDB_Patent

**CHENG JIEFENG**  
Correspondence · jiefengcheng@gmail.com

## Abstract

Predicting drug–target binding affinity for later patents requires generalizing across changes in the compounds and proteins being studied. We combine two neural affinity regressors with a chemical-neighbor estimate derived from training compounds measured on the same protein. The weight of this estimate increases with the similarity of the closest training analog. On the Therapeutics Data Commons (TDC) BindingDB_Patent benchmark, the ensemble achieved **0.574 ± 0.005 Pearson correlation** across five official split seeds, with 49,028 test predictions per seed. We provide the code, checkpoints, and prediction vectors needed to reproduce the result.

## Methods

**Inputs and neural predictors.** We canonicalized isomeric SMILES with RDKit and computed 1,024-bit chiral Morgan fingerprints with radius two. Unparseable SMILES received a zero vector and retained their original string as their identity. A frozen ESM-2 t6 8M UR50D encoder produced 320-dimensional layer-six protein representations. We encoded consecutive windows of up to 512 residues and averaged all residue vectors, excluding special tokens. We standardized protein features across unique training-fold proteins and affinity labels across training rows. [ESM-2 implementation and weights](https://github.com/facebookresearch/esm)

Each regressor projects the drug and protein inputs separately with tanh and concatenates the projections, their elementwise product, and their absolute difference. A ReLU hidden layer and a linear readout predict affinity. Projection and hidden widths were 32 and 64 for one regressor and 96 and 192 for the other, totaling 254,722 trainable parameters. Both used mean squared error on standardized labels, batch size 128, and four passes with bias-corrected Adam. The learning rate was 0.001 for the first two passes and 0.0005 for the last two. We averaged their predictions in the original affinity units to obtain the neural estimate.

**Chemical-neighbor correction.** For each query pair, we averaged repeated training measurements by canonical drug and considered up to eight other training drugs measured on the query protein. Neighbors were selected by Morgan-fingerprint Tanimoto similarity, and each affinity was weighted by the fourth power of its similarity. The final prediction adds half the squared maximum similarity times the difference between the neighbor estimate and the neural estimate. If no neighbor has positive similarity, the neural estimate is used directly. Each run builds its lookup only from its own training rows.

**Evaluation.** BindingDB_Patent uses patents from 2013–2018 for development and 2019–2021 for test. We chose the recipe by training on 2013–2017 and comparing candidates on 2018. We then used the official year-stratified development splits with seeds 1–5 and held the recipe fixed. Both regressors used their fourth-pass checkpoints for every seed. We saved all five vectors in the official test row order before scoring this ensemble. PyTDC 1.1.15 scored the vectors using its benchmark-group evaluator. [TDC benchmark protocol](https://tdcommons.ai/benchmark/dti_dg_group/overview/)

## Results

| Official split seed | Validation Pearson | Test Pearson |
|---|---:|---:|
| 1 | 0.895936 | 0.570218 |
| 2 | 0.893206 | 0.573234 |
| 3 | 0.896338 | 0.575465 |
| 4 | 0.894206 | 0.568566 |
| 5 | 0.893335 | 0.582062 |

The unrounded test mean was **0.573909**, with a population standard deviation of **0.004723**. PyTDC rounds each run before aggregating and reported **0.574 ± 0.005**. The standard deviation describes variation across five training splits evaluated on the same test rows.

An earlier baseline had already been scored on the public test split. A later challenger using wider same-protein chemical evidence performed better on validation and scored 0.569 ± 0.003 on the same test split. These successive evaluations limit what the comparison can establish about performance on a fresh holdout.

## Reproducibility

The public repository includes training and evaluation scripts, all ten frozen regressor checkpoints, the frozen protein representations, the five test prediction vectors, and the official scoring receipt. Training and neighbor lookup used MLX/Metal on an Apple M5 Max with 128 GiB of unified memory. The saved predictions can be independently scored on CPU using the official benchmark archive. [Reproducibility repository](https://github.com/jiefengcheng/bindingdb-chemical-neighbor-ensemble/tree/89345d20ed3ab36311752c5e86d1b2b621db5ec0)
