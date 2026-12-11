"""Fixed Morgan/ESM affinity regressors and same-target chemical-neighbor inference."""
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim


def official_split(years, seed):
    """TDC create_group_split: reset the legacy RNG per patent year."""
    train, valid = [], []
    for year in dict.fromkeys(years.tolist()):
        rows = np.flatnonzero(years == year)
        mask = np.random.RandomState(seed).rand(len(rows)) < 0.8
        train.append(rows[mask])
        valid.append(rows[~mask])
    return np.concatenate(train), np.concatenate(valid)


def initialize(drug_channels, width, seed):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, inputs, outputs in [
        ("drug", drug_channels, width), ("protein", 320, width),
        ("hidden", 4 * width, 2 * width), ("out", 2 * width, 1),
    ]:
        limit = (6 / (inputs + outputs)) ** 0.5
        weights[name + "_w"] = mx.array(rng.uniform(-limit, limit, (inputs, outputs)).astype(np.float32))
        weights[name + "_b"] = mx.zeros((outputs,))
    return weights


class PairRegressor:
    def __init__(self, drug, target, labels, drug_features, protein_features, train):
        self.drug = drug
        self.target = target
        self.drug_x = drug_features
        seen_proteins = protein_features[np.unique(target[train])]
        self.protein_x = mx.array((protein_features - seen_proteins.mean(0)) / seen_proteins.std(0).clip(1e-4))
        self.mean = float(labels[train].mean())
        self.std = float(labels[train].std())
        self.labels = mx.array((labels - self.mean) / self.std)

    def forward(self, weights, rows):
        drug = self.drug_x[mx.array(self.drug[rows, None])]
        target = self.protein_x[mx.array(self.target[rows, None])]
        a = mx.tanh(drug @ weights["drug_w"] + weights["drug_b"])[:, 0]
        b = mx.tanh(target @ weights["protein_w"] + weights["protein_b"])[:, 0]
        pair = mx.concatenate((a, b, a*b, mx.abs(a-b)), axis=-1)
        hidden = mx.maximum(0, pair @ weights["hidden_w"] + weights["hidden_b"])
        return (hidden @ weights["out_w"]).squeeze(-1) + weights["out_b"]

    def predict(self, weights, rows):
        batches = [np.asarray(self.forward(weights, rows[i:i+256])) * self.std + self.mean
                   for i in range(0, len(rows), 256)]
        result = np.concatenate(batches)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite prediction")
        return result

    def train(self, train, width, split_seed):
        weights = initialize(self.drug_x.shape[1], width, 41 + split_seed)
        optimizer = optim.Adam(learning_rate=0.001, bias_correction=True)
        shuffle = np.random.default_rng(2025 + split_seed)

        def loss(parameters, rows):
            return mx.mean(mx.square(self.forward(parameters, rows) - self.labels[mx.array(rows)]))

        value_and_grad = mx.value_and_grad(loss)
        for epoch in range(1, 5):
            if epoch == 3:
                optimizer.learning_rate = 0.0005
            order = shuffle.permutation(train)
            for i in range(0, len(order), 128):
                value, gradients = value_and_grad(weights, order[i:i+128])
                weights = optimizer.apply_gradients(gradients, weights)
                mx.eval(weights, optimizer.state, value)
        return weights


def chemical_neighbors(drug, target, y, bits, train, query):
    predicted = np.zeros(len(query), np.float32)
    strength = np.zeros(len(query), np.float32)
    for protein in np.unique(target[query]):
        rows = train[target[train] == protein]
        locations = np.flatnonzero(target[query] == protein)
        if not len(rows):
            continue
        ids, inv = np.unique(drug[rows], return_inverse=True)
        average = mx.array((np.bincount(inv, weights=y[rows]) / np.bincount(inv)).astype(np.float32))
        database = bits[mx.array(ids)]
        size = database.sum(1)
        for start in range(0, len(locations), 128):
            locations_batch = locations[start:start+128]
            drug_ids = drug[query[locations_batch]]
            q = bits[mx.array(drug_ids)]
            common = q @ database.T
            sim = common / mx.maximum(size[None, :] + q.sum(1)[:, None] - common, 1)
            sim = mx.where(mx.array(drug_ids)[:, None] == mx.array(ids)[None, :], 0, sim)
            k = min(8, len(ids))
            idx = mx.argpartition(-sim, k-1, axis=1)[:, :k]
            nearest = mx.take_along_axis(sim, idx, axis=1)
            weight = nearest**4
            predicted[locations_batch] = np.array((average[idx]*weight).sum(1) / mx.maximum(weight.sum(1), 1e-20))
            strength[locations_batch] = np.array(nearest.max(1))
    return predicted, strength


def combine(small, large, neighbor, similarity):
    neural = (small + large) / 2
    return neural + (neighbor - neural) * similarity**2 * 0.5
