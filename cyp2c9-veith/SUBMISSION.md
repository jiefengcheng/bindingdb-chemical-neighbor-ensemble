# TDC CYP2C9_Veith submission record

| Field | Entry |
|---|---|
| Model name | Joint GIN+ Chemical-Neighbor Ensemble |
| Benchmark group | ADMET Group |
| Benchmark | CYP2C9_Veith, CYP2C9 inhibition |
| Result | **0.810 ± 0.001 AUPRC** |
| PyTDC result | `{"cyp2c9_veith": [0.810, 0.001]}` |
| Independent runs | Five, seeds 1–5 |
| Contact and email | CHENG JIEFENG (jiefengcheng@gmail.com) |
| Hardware | Apple M5 Max, 128 GiB unified memory. MLX/Metal for GIN+ and CPU for CatBoost, SVM, and logistic regression. |
| Model size | 478,293 learned parameters per GIN+ checkpoint, including its original prediction head. Each run reads embeddings from two checkpoints of one training trajectory. The remaining components are two 800-tree CatBoost models, a precomputed-kernel SVM, and a four-input logistic combiner. |
| Code URL | [CYP2C9 replay package](https://github.com/jiefengcheng/bindingdb-chemical-neighbor-ensemble/tree/main/cyp2c9-veith) |
| Paper URL | [CYP2C9 technical report](https://github.com/jiefengcheng/bindingdb-chemical-neighbor-ensemble/blob/main/cyp2c9-veith/METHOD.md) |

## Short model description

The system predicts whether a molecule inhibits CYP2C9. It combines two probabilities for each molecule. The first, weighted at 80%, combines a chemical-feature CatBoost model, an eight-neighbor vote based on Morgan fingerprint similarity, and a molecular-similarity SVM. A logistic combiner learns how to use these signals on scaffold-separated out-of-fold predictions. The second probability, weighted at 20%, comes from a CatBoost model that sees the same chemistry features together with molecular graph embeddings from epochs 8 and 12 of a GFS GIN+ encoder trained from scratch.

## Evaluation note

We used TDC’s official scaffold benchmark and five development split seeds for validation. After locking the model design and settings on development data, each seed’s models were refit on all 9,673 development molecules. We saved and replayed all five test prediction vectors before scoring this model. Earlier and later variants were also measured on the same public test split. The score uses all 2,419 official test compounds, including 770 inhibitors. PyTDC 1.1.15 `admet_group.evaluate_many` gave **0.810 ± 0.001**. Full-precision AUPRC was **0.809798934 ± 0.001233610** (mean ± population SD). [Evaluation details](METHOD.md) · [Reproduction instructions](README.md) · [TDC submission guide](https://tdcommons.ai/benchmark/overview/)

| Seed | Test AUPRC |
|---:|---:|
| 1 | 0.810846 |
| 2 | 0.808498 |
| 3 | 0.809367 |
| 4 | 0.808659 |
| 5 | 0.811624 |

The public code package reproduces the official score and replays both fitted readouts from frozen inputs. It includes cached GIN+ embeddings.
