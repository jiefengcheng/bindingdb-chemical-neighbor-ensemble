# Verification

Both modes of `reproduce.py` returned the five archived full-precision scores and the PyTDC result `{"cyp2c9_veith": [0.81, 0.001]}` in the project environment. On this machine, the readout replay had zero maximum absolute error over 12,095 probabilities. The script verifies the package checksums, official CSV hash, seed order, molecule row identities, and per-seed AUPRC. The original native GFS replay receipt is also included. [Official scores](evidence/test-result.json) · [Native replay receipt](evidence/replay.json) · [Checksum list](manifest.json)

The verification used the project’s Apple silicon environment with Python 3.14.5, NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1, scikit-learn 1.8.0, CatBoost 1.2.10 and PyTDC 1.1.15. The Python 3.12 installation recipe targets PyTDC’s published dependency constraints. Verification used the project’s existing benchmark cache and dependencies.
