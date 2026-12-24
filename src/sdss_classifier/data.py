from __future__ import annotations
from pathlib import Path
import io
import zipfile
import requests
import numpy as np
import pandas as pd
from .io import write_json, sha256, utc_now

DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/diraf0/sloan-digital-sky-survey-dr18"
DATA_PAGE = "https://www.kaggle.com/datasets/diraf0/sloan-digital-sky-survey-dr18"
EXPECTED_SHA256 = "fc8aeac8176af9b37a46b2bff7798c06bb9ae779099afff6bfdfc85cc156911e"
CLASSES = ["GALAXY", "QSO", "STAR"]
ID_COLUMNS = ["objid", "specobjid", "run", "rerun", "camcol", "field", "plate", "mjd", "fiberid"]
BANDS = list("ugriz")
PHOTO_COLUMNS = BANDS + [f"{prefix}_{b}" for prefix in ["petroRad", "petroFlux", "petroR50", "psfMag", "expAB"] for b in BANDS]


def download_data(path="data/raw/SDSS_DR18.csv", force=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists():
        response = requests.get(DATA_URL, timeout=(15, 180))
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            matches = [n for n in archive.namelist() if Path(n).name == "SDSS_DR18.csv"]
            if len(matches) != 1:
                raise ValueError("Expected one SDSS_DR18.csv in the Kaggle archive")
            payload = archive.read(matches[0])
        if __import__("hashlib").sha256(payload).hexdigest() != EXPECTED_SHA256:
            raise ValueError("Dataset has changed. Review the new version before replacing the pinned CSV.")
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
    digest = sha256(path)
    if digest != EXPECTED_SHA256:
        raise ValueError("CSV checksum differs from the recorded assignment dataset")
    write_json("data/provenance.json", {"source": DATA_PAGE, "download_url": DATA_URL,
        "checked_at_utc": utc_now(), "file": str(path), "sha256": digest,
        "bytes": path.stat().st_size, "license_note": "See original Kaggle dataset and SDSS acknowledgement/data-use pages; data are not redistributed in Git."})
    return path


def load_data(path):
    frame = pd.read_csv(path, dtype={"objid": "string", "specobjid": "string"})
    required = PHOTO_COLUMNS + ["class", "ra", "dec", "redshift"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["class"].isna().any() or not set(frame["class"]).issubset(CLASSES):
        raise ValueError("Only GALAXY, QSO, STAR labels are accepted")
    if not np.isfinite(frame[["ra", "dec"]].to_numpy(dtype=float)).all():
        raise ValueError("Invalid sky coordinates")
    if not frame["ra"].between(0, 360, inclusive="left").all() or not frame["dec"].between(-90, 90).all():
        raise ValueError("Coordinates outside ICRS angular bounds")
    # The source row remains stable through deduplication and all split exports.
    frame.insert(0, "source_row", np.arange(len(frame), dtype=np.int64))
    key = frame["ra"].round(7).astype(str) + ":" + frame["dec"].round(7).astype(str)
    frame["object_key"] = key
    conflicts = frame.groupby("object_key")["class"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Repeated sky coordinates have conflicting labels; review before splitting")
    return frame


def unique_objects(frame):
    return frame.drop_duplicates("object_key", keep="first").reset_index(drop=True)
