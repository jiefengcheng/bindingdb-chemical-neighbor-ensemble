"""Build row-aligned features from the public archive, optionally regenerating frozen ESM features."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from inputs import ROOT, ARCHIVE_SHA256, ESM_SHA256, check, frame


def embed(sequences, model, alphabet):
    import torch
    windows = [(i, s[j:j+512]) for i, s in enumerate(sequences) for j in range(0, len(s), 512)]
    windows.sort(key=lambda pair: len(pair[1]))
    vectors = np.zeros((len(sequences), 320), np.float64)
    convert = alphabet.get_batch_converter()
    with torch.inference_mode():
        for i in range(0, len(windows), 8):
            batch = windows[i:i+8]
            _, _, tokens = convert(batch)
            hidden = model(tokens, repr_layers=[6])["representations"][6]
            for row, (seq_id, s) in enumerate(batch):
                vectors[seq_id] += hidden[row, 1:1+len(s)].sum(0).numpy()
    return (vectors / np.array([len(s) for s in sequences])[:, None]).astype(np.float32)


def regenerate(path, sequences, n_development_proteins):
    import torch
    import esm
    check(path, ESM_SHA256)
    torch.set_num_threads(4)
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    net, alphabet = esm.pretrained.load_model_and_alphabet_core("esm2_t6_8M_UR50D", state)
    net.eval()
    # The frozen development features were produced before the new test proteins were encoded.
    return np.concatenate([embed(part, net, alphabet) for part in
                           [sequences[:n_development_proteins], sequences[n_development_proteins:]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--esm-weights", type=Path, help="Rebuild embeddings with the official frozen weights")
    args = parser.parse_args()
    check(args.archive, ARCHIVE_SHA256)
    dev = frame(args.archive, "train_val", ["Drug", "Target", "Year", "Y"])
    test = frame(args.archive, "test", ["Drug", "Target", "Year"])
    if len(dev) != 183430 or len(test) != 49028:
        raise ValueError("Unexpected split size")
    if set(dev.Year) != set(range(2013,2019)) or set(test.Year) != {2019,2020,2021}:
        raise ValueError("Unexpected patent years")
    smi_ids, smiles = pd.factorize(pd.concat((dev.Drug, test.Drug), ignore_index=True))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    canonical, packed, indices = {}, [], []
    with rdBase.BlockLogs():
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi)
            key = Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else "invalid:" + smi
            if key not in canonical:
                canonical[key] = len(canonical)
                bits = np.zeros(1024, np.uint8) if mol is None else gen.GetFingerprintAsNumPy(mol)
                packed.append(np.packbits(bits))
            indices.append(canonical[key])
    drug = np.array(indices, np.int32)[smi_ids]
    target, seq = pd.factorize(pd.concat((dev.Target, test.Target), ignore_index=True).str.strip().str.upper())
    digest = hashlib.sha256("\n".join(seq).encode()).hexdigest()
    meta = json.loads((ROOT / "evidence/features.json").read_text())
    if digest != meta["sequence_order_sha256"]:
        raise ValueError("Protein order differs from the reference")
    path = ROOT / "evidence/protein-embeddings.npy"
    check(path, meta["protein_cache_sha256"])
    proteins = np.load(path)
    if args.esm_weights:
        restored = regenerate(args.esm_weights, list(seq), len(np.unique(target[:len(dev)])))
        print("Largest ESM regeneration difference:", float(np.abs(restored-proteins).max()))
        np.testing.assert_allclose(restored, proteins, atol=2e-5, rtol=2e-5)
        proteins = restored
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "features.npz").open("xb") as stream:
        np.savez(stream, fingerprints=np.stack(packed), proteins=proteins, drug=drug, target=target.astype(np.int32),
                 train_year=dev.Year.to_numpy(), y=dev.Y.to_numpy(np.float32), test_rows=len(dev)+np.arange(len(test)))
    print(f"Prepared {len(dev):,} development and {len(test):,} test inputs.")


if __name__ == "__main__":
    main()
