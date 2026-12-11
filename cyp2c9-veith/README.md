# CYP2C9_Veith leaderboard review package

[Draft form content](SUBMISSION.md) · [Model and evaluation details](METHOD.md)

This package verifies **0.810 ± 0.001 AUPRC** using the original frozen prediction vectors. It also provides a runnable replay of both fitted readouts. The replay rebuilds the fingerprint CatBoost probabilities, the logistic chemistry combiner, the joint CatBoost probabilities and the final 80/20 blend for all five seeds. It uses cached chemistry features, neighbor votes, SVM margins, and GIN+ embeddings.

## Score the frozen predictions or replay from cached inputs

Use Python 3.11 or 3.12 with PyTDC and CatBoost. PyTDC populates the ADMET benchmark cache if it is absent. You can also point at a preexisting cache containing `admet_group/cyp2c9_veith/test.csv`. The raw benchmark CSV and its labels are obtained from TDC.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --data-dir ./tdc-cache
.venv/bin/python reproduce.py --data-dir ./tdc-cache --replay-readouts
```

Both commands check the package hashes, the official test CSV hash, and test row identities. They verify all five full-precision seed scores and the TDC summary. The readout replay also checks probability agreement within 1e-12. The expected TDC result is `{"cyp2c9_veith": [0.81, 0.001]}`. [Frozen scores](evidence/test-result.json) · [Verification run](VERIFICATION.md)

## Reproduction scope

The package rebuilds the fitted readout predictions from supplied inputs, including frozen GIN+ embeddings. Regenerating the embeddings and retraining the models from raw SMILES are outside the scope of this release.

[TDC submission guide](https://tdcommons.ai/benchmark/overview/)
