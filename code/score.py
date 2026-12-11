"""Score five saved vectors on the original test rows, optionally with PyTDC's live evaluator."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
from scipy.stats import pearsonr
from inputs import ROOT, ARCHIVE_SHA256, MEMBER, check, frame


def official(archive, vectors):
    from tdc.benchmark_group import dti_dg_group
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        for name in ("train_val.csv","test.csv"):
            path = Path(tmp) / MEMBER / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(MEMBER + name) as src, path.open("wb") as dest:
                shutil.copyfileobj(src,dest)
        group = dti_dg_group(path=tmp)
        benchmark = group.get("BindingDB_Patent")
        assert len(benchmark["test"]) == vectors.shape[1]
        return group.evaluate_many([{benchmark["name"]: v} for v in vectors])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--predictions", type=Path, default=ROOT / "evidence/test-predictions.npz")
    p.add_argument("--pytdc", action="store_true")
    args = p.parse_args()
    check(args.archive, ARCHIVE_SHA256)
    y = frame(args.archive, "test", ["Y"]).Y.to_numpy(np.float64)
    with np.load(args.predictions) as saved:
        np.testing.assert_array_equal(saved["row"], np.arange(len(y)))
        np.testing.assert_array_equal(saved["seed"], range(1,6))
        vectors = saved["ensemble"]
    assert vectors.shape == (5,49028) and np.isfinite(vectors).all()
    scores = [float(np.corrcoef(y, v)[1,0]) for v in vectors]
    np.testing.assert_allclose(scores, [pearsonr(y, v.astype(np.float64)).statistic for v in vectors], rtol=0, atol=1e-12)
    rounded = [round(v,3) for v in scores]
    result = {"bindingdb_patent": [round(float(np.mean(rounded)),3),round(float(np.std(rounded)),3)]}
    if args.pytdc:
        assert official(args.archive, vectors) == result
    print(json.dumps(dict(per_seed=scores,mean=float(np.mean(scores)),population_sd=float(np.std(scores)),
                          tdc=result,official_evaluate_many_checked=args.pytdc),indent=2))


if __name__ == "__main__":
    main()
