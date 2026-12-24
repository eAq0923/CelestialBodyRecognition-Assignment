from __future__ import annotations
import platform
import subprocess
import sys
import time
from pathlib import Path
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from .data import CLASSES, load_data, unique_objects
from .features import ObservationPreprocessor
from .models import fit_mlp, probabilities
from .io import write_json, sha256, utc_now

VALID_MODELS = ["logistic", "hist_gradient_boosting", "mlp", "mlp_photometry", "mlp_no_engineering"]


def outer_split(frame, seed, test_size=0.1):
    train_ix, val_ix = train_test_split(np.arange(len(frame)), test_size=test_size,
        random_state=seed, stratify=frame["class"])
    if set(frame.iloc[train_ix]["object_key"]) & set(frame.iloc[val_ix]["object_key"]):
        raise ValueError("Same sky object occurs in training and validation")
    return train_ix, val_ix


def run_experiments(config, output="results", artifact_dir="artifacts"):
    out, artifacts = Path(output), Path(artifact_dir)
    for folder in [out, out/"splits", out/"predictions", artifacts]:
        folder.mkdir(parents=True, exist_ok=True)
    raw = load_data(config["data"])
    frame = unique_objects(raw)
    y = pd.Categorical(frame["class"], categories=CLASSES).codes.astype(np.int64)
    unknown = set(config["models"]) - set(VALID_MODELS)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    rows, details = [], []
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout)
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {"started_at_utc": utc_now(), "config": config, "data_sha256": sha256(config["data"]),
        "raw_rows": len(raw), "unique_objects": len(frame), "removed_repeated_coordinates": len(raw)-len(frame),
        "class_order": CLASSES, "platform": platform.platform(), "python": sys.version,
        "git_revision": revision, "git_dirty": dirty, "device": "cpu",
        "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "torch", "matplotlib"]}}
    write_json(out/"run_manifest.json", manifest)
    for seed in config["seeds"]:
        train_ix, val_ix = outer_split(frame, seed, config["test_size"])
        train_frame, val_frame = frame.iloc[train_ix], frame.iloc[val_ix]
        y_train, y_val = y[train_ix], y[val_ix]
        split = frame[["source_row", "object_key", "class"]].copy()
        split["split"] = "train"
        split.loc[val_ix, "split"] = "validation"
        split.to_csv(out/"splits"/f"seed_{seed}.csv", index=False)
        for name in config["models"]:
            print(f"Training {name}, seed={seed}, train={len(train_ix)}, validation={len(val_ix)}", flush=True)
            start = time.perf_counter()
            is_mlp = name.startswith("mlp")
            include_redshift = name != "mlp_photometry"
            engineered = name != "mlp_no_engineering"
            if is_mlp:
                model, preprocessor, training = fit_mlp(train_frame, y_train, seed, config, include_redshift, engineered)
                proba = probabilities(model, preprocessor.transform(val_frame))
                checkpoint = {"state_dict": model.state_dict(), "n_features": len(preprocessor.columns_),
                    "hidden": config["hidden"], "dropout": config["dropout"], "classes": CLASSES,
                    "model_name": name, "seed": seed, "data_sha256": manifest["data_sha256"]}
                torch.save(checkpoint, artifacts/f"{name}_{seed}.pt")
                joblib.dump(preprocessor, artifacts/f"{name}_{seed}_preprocessor.joblib")
            else:
                preprocessor = ObservationPreprocessor()
                x_train = preprocessor.fit_transform(train_frame)
                x_val = preprocessor.transform(val_frame)
                if name == "logistic":
                    model = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=seed)
                else:
                    model = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.08,
                        max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0,
                        class_weight="balanced", early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=20, random_state=seed)
                with threadpool_limits(limits=config["threads"]):
                    model.fit(x_train, y_train)
                    proba = model.predict_proba(x_val)
                training = {"fitted_rows": len(train_ix), "iterations": np.asarray(model.n_iter_).tolist()}
                joblib.dump({"model": model, "preprocessor": preprocessor, "classes": CLASSES}, artifacts/f"{name}_{seed}.joblib")
            elapsed = time.perf_counter() - start
            pred = proba.argmax(axis=1)
            row = {"model": name, "seed": seed, "train_rows": len(train_ix), "validation_rows": len(val_ix),
                "features": len(preprocessor.columns_), "accuracy": accuracy_score(y_val, pred),
                "macro_f1": f1_score(y_val, pred, average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_val, pred),
                "log_loss": log_loss(y_val, proba, labels=np.arange(3)), "seconds": elapsed}
            rows.append(row)
            details.append({**row, "feature_names": preprocessor.columns_, "training": training,
                "classification_report": classification_report(y_val, pred, labels=np.arange(3), target_names=CLASSES, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(y_val, pred, labels=np.arange(3)).tolist(),
                "train_class_counts": train_frame["class"].value_counts().to_dict(),
                "validation_class_counts": val_frame["class"].value_counts().to_dict()})
            prediction = val_frame[["source_row", "ra", "dec", "class"]].copy()
            prediction["predicted_class"] = np.asarray(CLASSES)[pred]
            for i, label in enumerate(CLASSES):
                prediction[f"p_{label}"] = proba[:, i]
            prediction.to_csv(out/"predictions"/f"{name}_{seed}.csv", index=False)
            # Persist after each model so a failed later run doesn't erase evidence.
            pd.DataFrame(rows).to_csv(out/"metrics.csv", index=False)
            write_json(out/"details.json", details)
            print(f"  accuracy={row['accuracy']:.5f}, macro-F1={row['macro_f1']:.5f}, {elapsed:.1f}s", flush=True)
    summary = pd.DataFrame(rows).groupby("model", sort=False).agg(
        runs=("accuracy", "size"), accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), seconds_mean=("seconds", "mean")).reset_index()
    summary.to_csv(out/"summary.csv", index=False)
    manifest["finished_at_utc"] = utc_now()
    manifest["total_model_runs"] = len(rows)
    write_json(out/"run_manifest.json", manifest)
    return summary


def predict_csv(input_path, checkpoint_path, output_path):
    from .models import MLP
    checkpoint_path = Path(checkpoint_path)
    # Only load checkpoints produced by this project or another trusted source.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    preprocessor = joblib.load(checkpoint_path.with_name(checkpoint_path.stem + "_preprocessor.joblib"))
    model = MLP(checkpoint["n_features"], checkpoint["hidden"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    frame = pd.read_csv(input_path, dtype={"objid": "string", "specobjid": "string"})
    proba = probabilities(model, preprocessor.transform(frame))
    output = frame[[c for c in ["objid", "ra", "dec"] if c in frame]].copy()
    output["predicted_class"] = np.array(checkpoint["classes"])[proba.argmax(axis=1)]
    for i, name in enumerate(checkpoint["classes"]):
        output[f"p_{name}"] = proba[:, i]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output
