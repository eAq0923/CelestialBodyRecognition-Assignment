from __future__ import annotations
import numpy as np
import pandas as pd
from .data import BANDS, PHOTO_COLUMNS


def clean_observations(frame, include_redshift=True):
    """Fixed physical rules only. No statistics learned from the whole dataset.

    Negative flux and small negative spectroscopic redshift are valid measurements.
    Only explicit -9999 sentinel values are removed globally.
    """
    cols = PHOTO_COLUMNS + (["redshift"] if include_redshift else [])
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model inputs: {sorted(missing)}")
    x = frame[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    x = x.replace([np.inf, -np.inf, -9999.0], np.nan)
    for col in x:
        if col.startswith(("petroRad_", "petroR50_")):
            x.loc[x[col] <= 0, col] = np.nan
        elif col.startswith("expAB_"):
            x.loc[(x[col] <= 0) | (x[col] > 1), col] = np.nan
        elif col in BANDS or col.startswith("psfMag_"):
            x.loc[(x[col] < -40) | (x[col] > 60), col] = np.nan
    return x


def make_features(frame, include_redshift=True, engineered=True):
    x = clean_observations(frame, include_redshift)
    if engineered:
        for a, b in zip(BANDS[:-1], BANDS[1:]):
            x[f"color_{a}_{b}"] = x[a] - x[b]
            x[f"psf_color_{a}_{b}"] = x[f"psfMag_{a}"] - x[f"psfMag_{b}"]
        for b in BANDS:
            # These are empirical profile differences, not the official SDSS
            # psfMag - cModelMag star/galaxy separator (no cModelMag supplied).
            x[f"psf_minus_mag_{b}"] = x[f"psfMag_{b}"] - x[b]
            x[f"radius_ratio_{b}"] = x[f"petroRad_{b}"] / x[f"petroR50_{b}"]
    for b in BANDS:
        x[f"petroFlux_{b}"] = np.arcsinh(x[f"petroFlux_{b}"] / 10.0)
        x[f"petroRad_{b}"] = np.log1p(x[f"petroRad_{b}"])
        x[f"petroR50_{b}"] = np.log1p(x[f"petroR50_{b}"])
    if include_redshift:
        x["redshift"] = np.arcsinh(100 * x["redshift"])
    return x.replace([np.inf, -np.inf], np.nan)


class ObservationPreprocessor:
    """Fit medians, clipping limits and robust scales using training rows only."""
    def __init__(self, include_redshift=True, engineered=True):
        self.include_redshift = include_redshift
        self.engineered = engineered

    def fit(self, frame):
        x = make_features(frame, self.include_redshift, self.engineered)
        self.columns_ = list(x.columns)
        self.medians_ = x.median().fillna(0.0)
        x = x.fillna(self.medians_)
        self.lower_ = x.quantile(0.001)
        self.upper_ = x.quantile(0.999)
        x = x.clip(self.lower_, self.upper_, axis=1)
        self.center_ = x.median()
        self.scale_ = (x.quantile(0.75) - x.quantile(0.25)).replace(0, 1.0)
        self.fitted_rows_ = len(frame)
        return self

    def transform(self, frame):
        if not hasattr(self, "columns_"):
            raise RuntimeError("Preprocessor must be fitted before prediction")
        x = make_features(frame, self.include_redshift, self.engineered)[self.columns_]
        x = x.fillna(self.medians_).clip(self.lower_, self.upper_, axis=1)
        return ((x - self.center_) / self.scale_).to_numpy(dtype=np.float32)

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)
