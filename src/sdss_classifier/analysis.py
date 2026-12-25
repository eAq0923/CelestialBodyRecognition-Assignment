from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_data, unique_objects, CLASSES, ID_COLUMNS, PHOTO_COLUMNS
from .features import clean_observations, make_features
from .io import write_json, read_json

COLORS = {"GALAXY": "#0e938c", "QSO": "#d58a24", "STAR": "#5374b5"}
MODEL_LABELS = {"logistic": "Logistic regression", "hist_gradient_boosting": "Gradient boosting",
    "mlp": "MLP + engineered + redshift", "mlp_photometry": "MLP photometry only", "mlp_no_engineering": "MLP without engineered features"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelcolor": "#27364b",
        "text.color": "#172a42", "xtick.color": "#46566b", "ytick.color": "#46566b", "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": 0.15, "axes.axisbelow": True})


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def explore(data_path, output="results"):
    out = Path(output)
    figures = out/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    frame = load_data(data_path)
    unique = unique_objects(frame)
    clean = clean_observations(frame)
    # unique_objects resets its index; align cleaned observations by source_row.
    unique_clean = clean.iloc[unique["source_row"].to_numpy()].reset_index(drop=True)
    native = frame[PHOTO_COLUMNS + ["redshift"]].apply(pd.to_numeric, errors="coerce")
    invalid = clean.isna().sum()
    quality = {"raw_rows": len(frame), "original_columns": len(frame.columns)-2, "predictor_columns": len(frame.columns)-3,
        "class_counts": frame["class"].value_counts().to_dict(), "unique_class_counts": unique["class"].value_counts().to_dict(),
        "unique_rows": len(unique), "repeated_coordinate_rows": len(frame)-len(unique),
        "exact_duplicate_rows": int(frame.drop(columns=["source_row", "object_key"]).duplicated().sum()),
        "literal_null_cells": int(frame.drop(columns=["source_row", "object_key"]).isna().sum().sum()),
        "sentinel_minus9999_cells": int(native.eq(-9999).sum().sum()),
        "invalid_measurements_by_column": invalid[invalid > 0].to_dict(),
        "invalid_measurement_cells": int(invalid.sum()), "affected_rows": int(clean.isna().any(axis=1).sum()),
        "negative_flux_cells_preserved": int(sum((clean[f"petroFlux_{b}"] < 0).sum() for b in "ugriz")),
        "negative_redshifts_preserved": int((clean["redshift"] < 0).sum()),
        "excluded_columns": ID_COLUMNS + ["ra", "dec"],
        "native_features_with_redshift": len(PHOTO_COLUMNS)+1, "engineered_features_with_redshift": make_features(unique).shape[1]}
    write_json(out/"data_quality.json", quality)
    native.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T.to_csv(out/"numeric_description.csv", index_label="feature")
    clean.assign(label=frame["class"]).groupby("label").median().to_csv(out/"class_feature_medians.csv")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    counts = frame["class"].value_counts().reindex(CLASSES)
    bars = axes[0].bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index], width=0.6)
    axes[0].bar_label(bars, labels=[f"{v:,}\n{v/len(frame):.1%}" for v in counts], padding=4, fontsize=10)
    axes[0].set_ylim(0, counts.max()*1.3)
    axes[0].set(title="Class balance - raw observations", ylabel="Observations")
    bad = invalid[invalid > 0].sort_values()
    axes[1].barh(bad.index, bad.values, color="#647d99")
    axes[1].set(title="Invalid / missing measurements", xlabel="Cells (before imputation)")
    save(fig, figures/"data_overview.png")
    features = make_features(unique, include_redshift=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.9), constrained_layout=True)
    sample = unique.sample(min(12000, len(unique)), random_state=42)
    for label in CLASSES:
        part = sample[sample["class"] == label]
        ax.scatter(part["g"]-part["r"], part["u"]-part["g"], s=6, alpha=0.3, color=COLORS[label], label=label, rasterized=True)
    ax.set(xlabel="g - r (mag)", ylabel="u - g (mag)", xlim=(-1, 2.6), ylim=(-0.6, 3.6), title="Colour-colour diagram - fixed random sample")
    ax.legend(markerscale=3, frameon=False)
    save(fig, figures/"color_color.png")

    # A direct redshift view complements the transformed feature panel below.
    # The display range is only for readability; no rows are removed from data.
    fig, ax = plt.subplots(figsize=(7.8, 4.2), constrained_layout=True)
    for label in CLASSES:
        values = unique_clean.loc[unique["class"] == label, "redshift"].dropna().clip(-0.02, 2.0)
        ax.hist(values, bins=np.linspace(-0.02, 2.0, 100), density=True,
            histtype="step", linewidth=1.7, label=label, color=COLORS[label])
    ax.set_yscale("log")
    ax.set(xlabel="redshift (display clipped to [-0.02, 2.0])", ylabel="Density (log scale)",
        title="Redshift distribution by object class")
    ax.legend(frameon=False)
    save(fig, figures/"redshift_by_class.png")

    # This is an empirical difference between the supplied PSF magnitude and
    # the supplied band magnitude. The CSV does not establish that the latter
    # is cModelMag, so the label deliberately avoids the official PSF-model name.
    fig, ax = plt.subplots(figsize=(7.8, 4.2), constrained_layout=True)
    for label in CLASSES:
        values = unique_clean.loc[unique["class"] == label, "psfMag_g"] - unique_clean.loc[unique["class"] == label, "g"]
        values = values.dropna().clip(-1, 3)
        ax.hist(values, bins=70, histtype="step", linewidth=1.7, label=label, color=COLORS[label])
    ax.set_yscale("log")
    ax.set(xlabel="psfMag_g - g (mag; empirical profile difference)", ylabel="Observations (log scale)",
        title="Profile-difference distribution by object class")
    ax.legend(frameon=False)
    save(fig, figures/"profile_difference.png")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), constrained_layout=True)
    for label in CLASSES:
        mask = unique["class"] == label
        for ax, col, title in zip(axes, ["redshift", "petroRad_r", "psf_minus_mag_r"], ["asinh(100 x redshift)", "log(1 + r-band Petrosian radius)", "r-band PSF minus reported magnitude"]):
            values = features.loc[mask, col].dropna()
            lo, hi = features[col].quantile([0.005,0.995])
            ax.hist(values.clip(lo, hi), bins=65, density=True, histtype="step", linewidth=1.4, label=label, color=COLORS[label])
            ax.set(title=title, ylabel="Density")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, figures/"feature_distributions.png")
    selected = ["u", "g", "r", "i", "z", "petroFlux_r", "petroRad_r", "petroR50_r", "psfMag_r", "expAB_r", "redshift", "color_u_g", "color_g_r", "psf_minus_mag_r", "radius_ratio_r"]
    corr = features[selected].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 6.7), constrained_layout=True)
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.grid(False)
    ax.set_xticks(range(len(selected)), selected, rotation=65, ha="right", fontsize=8)
    ax.set_yticks(range(len(selected)), selected, fontsize=8)
    ax.set_title("Selected features - Spearman correlation")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Spearman rho")
    save(fig, figures/"correlation.png")
    return quality


def plot_results(output="results"):
    out = Path(output)
    figures = out/"figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(out/"summary.csv")
    details = read_json(out/"details.json")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    labels = [MODEL_LABELS[m] for m in summary["model"]]
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro F1"]):
        y = np.arange(len(summary))
        ax.barh(y, summary[f"{metric}_mean"]*100, xerr=summary[f"{metric}_std"]*100,
            color=["#0e938c" if name == "mlp" else "#6884a4" for name in summary["model"]], capsize=4)
        ax.set_yticks(y, labels if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set(xlim=(75, 100.7), xlabel=f"{title} (%) - mean +/- sample SD", title=title)
        for idx, value in enumerate(summary[f"{metric}_mean"]):
            ax.text(76, idx, f"{value:.2%}", va="center", color="white", fontsize=9)
    save(fig, figures/"model_comparison.png")
    mlp = [d for d in details if d["model"] == "mlp"]
    if not mlp:
        return
    total = np.sum([d["confusion_matrix"] for d in mlp], axis=0)
    normalized = total / total.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), constrained_layout=True)
    for ax, values, title in zip(axes, [total, normalized], ["Pooled validation predictions (3 splits)", "Row-normalized confusion matrix"]):
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                text = f"{values[i,j]:.1%}" if values is normalized else f"{values[i,j]:,}"
                ax.text(j, i, text, ha="center", va="center", color="white" if normalized[i,j] > 0.6 else "#24364d")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set(xlabel="Predicted label", ylabel="True label", title=title)
    save(fig, figures/"confusion_mlp.png")
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), constrained_layout=True)
    for d in mlp:
        h = pd.DataFrame(d["training"]["history"])
        axes[0].plot(h.epoch, h.loss, label=f"seed {d['seed']}")
        axes[1].plot(h.epoch, h.inner_macro_f1, label=f"seed {d['seed']}")
        axes[1].axvline(d["training"]["best_epoch"], color="#7d8b9d", alpha=0.25, linestyle="--")
    axes[0].set(xlabel="Inner training epoch", ylabel="Weighted cross entropy", title="MLP learning curves")
    axes[1].set(xlabel="Inner training epoch", ylabel="Macro F1", title="Inner stopping set only")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False)
    save(fig, figures/"training_curves.png")
