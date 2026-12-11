# BindingDB_Patent leaderboard submission draft

| Field | Draft entry |
|---|---|
| Model display name (proposed) |  Chemical-Neighbor Ensemble |
| Benchmark group | Drug–Target Interaction Domain Generalization (DTI_DG_Group) |
| Benchmark | BindingDB_Patent |
| Performance | **0.574 ± 0.005 Pearson correlation** |
| PyTDC result | `{"bindingdb_patent": [0.574, 0.005]}` |
| Independent runs | 5 |
| Hardware | Apple M5 Max, 128 GiB unified memory. MLX/Metal for the predictors and neighbor search. PyTorch on CPU for frozen protein feature extraction. |
| Trainable parameters | 254,722 per run across the two regressors, in addition to a frozen ESM-2 8M feature encoder. |
| Contact / affiliation / email | CHENG JIEFENG (jiefengcheng@gmail.com) |
| Public code or archival URL | [Standalone reproducibility package](https://github.com/jiefengcheng/bindingdb-chemical-neighbor-ensemble) |
| Paper URL | [Public preprint](https://github.com/jiefengcheng/bindingdb-chemical-neighbor-ensemble/releases/tag/bindingdb-preprint-v1) |

## Short model description

We predict drug–target binding affinity from molecular structure, protein sequence and measured affinities of structurally similar drugs for the same protein. Two regressors of widths 32 and 96 combine a chiral Morgan fingerprint with a frozen ESM-2 protein embedding. Their predictions are averaged. For each query drug, we retrieve up to eight other drugs measured against its target from that run’s training split. Close analogs receive more weight in the affinity estimate. The similarity of the closest analog determines how strongly that estimate influences the final prediction. When no analog has positive similarity, the model uses the neural average.

## Evaluation note for reviewers

The official benchmark uses 2013–2018 patents for development and 2019–2021 patents for testing. We used the year-stratified 20% validation split with seeds 1–5. A temporal development comparison trained on 2013–2017 and selected the two-regressor, epoch-four, neighbor blend on 2018. We then held that recipe fixed across all five runs. An earlier one-pass baseline had already been evaluated on the test split before this model was developed. For this entry, we chose the recipe on development data, saved all five test prediction vectors before scoring them, and retained every run.

PyTDC 1.1.15 `dti_dg_group.evaluate_many` returned **0.574 ± 0.005** on all **49,028** official test rows per run. Unrounded mean Pearson was **0.573909021**, with population SD **0.004722605**.

| Split seed | Training rows | Validation rows | Validation Pearson | Test Pearson |
|---|---:|---:|---:|---:|
| 1 | 146,800 | 36,630 | 0.895936 | 0.570218 |
| 2 | 146,439 | 36,991 | 0.893206 | 0.573234 |
| 3 | 146,865 | 36,565 | 0.896338 | 0.575465 |
| 4 | 146,156 | 37,274 | 0.894206 | 0.568566 |
| 5 | 146,390 | 37,040 | 0.893335 | 0.582062 |

[Reproducibility instructions](README.md) · [Evaluation details](METHOD.md) · [Official evaluator output](evidence/official-score.json) · [TDC benchmark protocol](https://tdcommons.ai/benchmark/dti_dg_group/overview/) · [TDC submission guide](https://tdcommons.ai/benchmark/overview/)

## Subsequent public benchmark comparison

After the 0.574 candidate was scored, we developed one wider chemical-neighbor challenger. It passed a development-only selection rule in both forward years and on all five official validation splits. Its recipe and all five prediction vectors were frozen before its single official test evaluation. It scored 0.569 ± 0.003. We retained the original 0.574 ± 0.005 candidate for this draft. The same public test split has therefore been used for multiple successive models in this project. [Final comparison and seed scores](evidence/final-challenge.json) · [Challenger selection rule](evidence/final-challenge-plan.json)
