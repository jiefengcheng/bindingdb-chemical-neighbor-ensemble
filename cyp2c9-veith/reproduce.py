"""Verify and score frozen predictions or replay the fitted readouts."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BENCHMARK = 'cyp2c9_veith'
SEEDS = np.arange(1, 6)


def read_json(path):
    return json.loads(path.read_text())


def verify_files():
    for name, expected in read_json(ROOT/'manifest.json').items():
        actual = sha256((ROOT/name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {name}')


def replay_readouts(predictions):
    from catboost import CatBoostClassifier
    from scipy.special import expit, logit

    with np.load(ROOT/'fixtures/readout-inputs.npz') as inputs:
        np.testing.assert_array_equal(inputs['key'], predictions['key'])
        chemistry = inputs['chemistry']
        graph = inputs['graph']
        neighbors = inputs['neighbor_and_kernel']
    stack_scores = []
    joint_scores = []
    for row, head in enumerate(read_json(ROOT/'models/stack-heads.json')):
        seed = head['seed']
        if seed != SEEDS[row]:
            raise ValueError('Unexpected seed order')
        fp = CatBoostClassifier().load_model(str(ROOT/f'models/fingerprint-{seed}.cbm'))
        fingerprint = fp.predict_proba(chemistry, thread_count=4)[:, 1]
        vote, closest, margin = neighbors[row].T
        difference = vote - fingerprint
        meta = np.column_stack((logit(np.clip(fingerprint, 1e-7, 1 - 1e-7)),
                                difference, difference * closest**2, margin))
        standardized = (meta - head['mean']) / head['scale']
        stack_scores.append(expit(standardized @ np.asarray(head['weights']) + head['intercept']))
        joint = CatBoostClassifier().load_model(str(ROOT/f'models/joint-{seed}.cbm'))
        features = np.column_stack((chemistry, graph[row]))
        joint_scores.append(joint.predict_proba(features, thread_count=4)[:, 1])
    blend = 0.8 * np.stack(stack_scores) + 0.2 * np.stack(joint_scores)
    for name, values in (('stack', stack_scores), ('joint_tree', joint_scores), ('blend', blend)):
        np.testing.assert_allclose(values, predictions[name], atol=1e-12, rtol=0)
    print(f'Maximum readout replay error: {np.max(np.abs(blend - predictions["blend"])):.3g}')
    return blend


def score(data_dir, predictions, scores, expected):
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from tdc.benchmark_group import admet_group

    group = admet_group(path=str(data_dir))
    test_path = data_dir/'admet_group'/BENCHMARK/'test.csv'
    if sha256(test_path.read_bytes()).hexdigest() != expected['csv_sha256']:
        raise ValueError(f'Official test CSV hash mismatch for {test_path}')
    official = pd.read_csv(test_path, usecols=['Drug_ID','Drug','Y'])
    keys = [sha256(f'{drug_id}\t{smiles}'.encode()).hexdigest()
            for drug_id, smiles in zip(official.Drug_ID, official.Drug, strict=True)]
    np.testing.assert_array_equal(predictions['key'], keys)
    np.testing.assert_array_equal(predictions['row'], np.arange(len(official)))
    y = official.Y.to_numpy()
    if len(y) != expected['rows'] or y.sum() != expected['positives']:
        raise ValueError('Unexpected test counts')
    tdc_result = group.evaluate_many([{BENCHMARK: row} for row in scores])
    exact = np.asarray([average_precision_score(y, row) for row in scores])
    reference = expected['joint_blend']
    np.testing.assert_allclose(exact, reference['per_seed'], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(tdc_result[BENCHMARK], [reference['tdc_mean'], reference['tdc_sd']])
    return {BENCHMARK: list(tdc_result[BENCHMARK]), 'per_seed': exact.tolist(),
            'unrounded_mean': float(exact.mean()), 'unrounded_population_sd': float(exact.std())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path, help='PyTDC benchmark cache root')
    parser.add_argument('--replay-readouts', action='store_true')
    args = parser.parse_args()
    verify_files()
    if version('PyTDC') != '1.1.15':
        raise ValueError('This packet uses PyTDC 1.1.15')
    expected = read_json(ROOT/'evidence/test-result.json')
    with np.load(ROOT/'fixtures/locked-predictions.npz') as predictions:
        np.testing.assert_array_equal(predictions['seed'], SEEDS)
        scores = predictions['blend']
        np.testing.assert_array_equal(scores, 0.8 * predictions['stack'] + 0.2 * predictions['joint_tree'])
        if args.replay_readouts:
            scores = replay_readouts(predictions)
        print(json.dumps(score(args.data_dir, predictions, scores, expected), indent=2))


if __name__ == '__main__':
    main()
