"""Official BindingDB_Patent archive identity and dataset members."""
import hashlib
from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "4708233b8536d856a9ee6522623e4d44bbf7d2efc1c8496e69f6cd2c6482457a"
ESM_SHA256 = "46f002a9870c9bdecd0ea887acb1f9a38a6b561e8f8bf8a6990b679b9d31b928"
MEMBER = "dti_dg_group/bindingdb_patent/"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def check(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def frame(archive, member, columns):
    with zipfile.ZipFile(archive) as z:
        with z.open(MEMBER + member + ".csv") as stream:
            return pd.read_csv(stream, usecols=columns, low_memory=False)
