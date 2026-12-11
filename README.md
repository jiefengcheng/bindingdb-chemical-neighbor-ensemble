# GFS Chemical-Neighbor Ensemble for BindingDB_Patent

The five frozen runs score **0.574 ± 0.005 test Pearson**. This package includes all ten trained regressor checkpoints, the five prediction vectors, frozen protein representations, feature preparation and model code, and the official evaluator receipt. The dataset and pretrained ESM weights are obtained from their original publishers. Commands below run from the directory containing this README. Use a new output directory for each run.

## 1. Score the saved predictions

This path runs on CPU. Get the official TDC archive and verify its identity. The script also checks its SHA-256 before loading any labels.

```sh
curl -fL --retry 3 -o dti_dg_group.zip https://dataverse.harvard.edu/api/access/datafile/4742443
python3 -m venv .venv-score
. .venv-score/bin/activate
python -m pip install -r requirements-score.txt
python code/score.py --archive dti_dg_group.zip
deactivate
```

The expected archive SHA-256 is `4708233b8536d856a9ee6522623e4d44bbf7d2efc1c8496e69f6cd2c6482457a`. For the official API check, create a separate environment with Python 3.11 and PyTDC 1.1.15, then run the same command with `--pytdc`. The scorer makes the archive’s two original CSVs available to the TDC loader and calls `group.evaluate_many` with one dictionary per seed. Expected output includes `{"bindingdb_patent": [0.574, 0.005]}`. [PyTDC release](https://pypi.org/project/PyTDC/1.1.15/) · [Reference output](evidence/official-score.json)

## 2. Rebuild features and replay every frozen checkpoint

The measured environment was an Apple M5 Max with 128 GiB unified memory, macOS 27.3, Python 3.14.5 and MLX/Metal at commit `4367c73b60541ddd5a266ce4644fd93d20223b6e`. The dependency file uses that source revision. Building MLX on Apple silicon requires Xcode with the Metal toolchain and CMake 3.25 or later. [MLX build instructions](https://ml-explore.github.io/mlx/build/html/install.html)

```sh
python3.14 -m venv .venv-mlx
. .venv-mlx/bin/activate
python -m pip install -r requirements-mlx.txt
export MLX_ENABLE_TF32=0
python code/prepare.py --archive dti_dg_group.zip --out work/prepared
python code/run.py --features work/prepared/features.npz --out work/replay
python code/score.py --archive dti_dg_group.zip --predictions work/replay/test-predictions.npz
```

Preparation regenerates the canonical drug IDs, fingerprints and protein IDs and verifies the cached embeddings against the ordered sequence list. Inference rebuilds the neighbor index from each seed’s training data and checks every replayed prediction against the archived reference.

## 3. Regenerate the protein embeddings or refit the ensemble

To rebuild all ESM representations, use the same MLX environment with PyTorch 2.12.0 and fair-esm 2.0.0. The script checks the weight file SHA-256 before loading it. This path generates embeddings from raw sequences in the public archive, including the later test proteins, without using test labels.

```sh
python -m pip install torch==2.12.0 fair-esm==2.0.0
curl -fL --retry 3 -o esm2_t6_8M_UR50D.pt https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t6_8M_UR50D.pt
python code/prepare.py --archive dti_dg_group.zip --out work/from-sequences --esm-weights esm2_t6_8M_UR50D.pt
python code/run.py --refit --features work/from-sequences/features.npz --out work/refit
python code/score.py --archive dti_dg_group.zip --predictions work/refit/test-predictions.npz
```

A separate run of the packaged code on the measured host regenerated all embeddings exactly, replayed all 245,140 predictions exactly and refit all ten checkpoints with zero maximum parameter difference. MLX argpartition resolves ties in the chemical lookup, so retain the recorded runtime for exact numerical replay. Independent scoring of the included predictions only requires the CPU path above.

[Submission draft](SUBMISSION.md) · [Method details](METHOD.md) · [Refit check](evidence/refit-check.json) · [Model selection record](evidence/selection.json)
