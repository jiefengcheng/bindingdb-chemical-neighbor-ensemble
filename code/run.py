"""Replay the included checkpoints, or refit the fixed recipe in a new output directory."""
import argparse
from pathlib import Path
import mlx.core as mx
import numpy as np
from inputs import ROOT
from model import PairRegressor, chemical_neighbors, combine, official_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    mx.set_cache_limit(256 * 1024**2)
    with np.load(args.features) as f:
        drug, target, labels = f["drug"], f["target"], f["y"]
        bits = mx.array(np.unpackbits(f["fingerprints"], axis=1)).astype(mx.float32)
        proteins, years, rows = f["proteins"], f["train_year"], f["test_rows"]
    variants, prediction_rows = [], []
    for seed in range(1,6):
        train, valid = official_split(years, seed)
        data = PairRegressor(drug, target, labels, bits, proteins, train)
        outputs = []
        for width in (32,96):
            name = f"w{width}e4.npz"
            if args.refit:
                weights = data.train(train, width, seed)
                folder = args.out / f"seed-{seed}"
                folder.mkdir(exist_ok=True)
                mx.savez(str(folder / name), **weights)
            else:
                weights = mx.load(str(ROOT / "checkpoints" / f"seed-{seed}" / name))
            outputs.append(data.predict(weights, rows))
        near, sim = chemical_neighbors(drug, target, labels, bits, train, rows)
        result = combine(outputs[0], outputs[1], near, sim)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite prediction")
        variants.append(result)
        prediction_rows.append(seed)
        print(f"Seed {seed}: {len(train)} train, {len(valid)} validation, {len(rows)} predictions.", flush=True)
    predictions = np.stack(variants)
    np.savez_compressed(args.out / "test-predictions.npz", row=rows-len(years),
                        seed=np.array(prediction_rows), ensemble=predictions)
    if not args.refit:
        with np.load(ROOT / "evidence/test-predictions.npz") as ref:
            print("Largest replay difference:", float(np.max(np.abs(predictions-ref["ensemble"]))))
            np.testing.assert_allclose(predictions, ref["ensemble"], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    main()
