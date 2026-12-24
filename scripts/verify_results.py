"""Audit saved predictions, split memberships, metrics and checkpoint reproduction.

Run from the project root after the full experiment:
    python scripts/verify_results.py --retrain-check
"""
from pathlib import Path
import argparse
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sdss_classifier.data import CLASSES, EXPECTED_SHA256, load_data, unique_objects
from sdss_classifier.experiment import outer_split
from sdss_classifier.models import MLP, probabilities, fit_mlp
from sdss_classifier.io import read_json, write_json, sha256, utc_now


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(retrain_check=False):
    config = read_json("config.json")
    require(sha256(config["data"]) == EXPECTED_SHA256, "CSV hash changed")
    data = unique_objects(load_data(config["data"]))
    metrics = pd.read_csv("results/metrics.csv")
    summary = pd.read_csv("results/summary.csv").set_index("model")
    details = {(d["model"],d["seed"]):d for d in read_json("results/details.json")}
    require(set(zip(metrics.model,metrics.seed)) == {(n,s) for n in config["models"] for s in config["seeds"]}, "Missing model runs")
    require(len(metrics) == 15, "Official assignment requires exactly 15 model runs")
    overlap = {}
    validation_members = []
    for seed in config["seeds"]:
        split = pd.read_csv(f"results/splits/seed_{seed}.csv", dtype={"object_key":str})
        train, val = split[split.split=="train"], split[split.split=="validation"]
        require(len(split)==len(data), "Split row count differs")
        require(len(set(split.source_row))==len(data), "Repeated source row in split")
        require(not (set(train.object_key) & set(val.object_key)), "Object leakage in saved split")
        ti,vi=outer_split(data,seed,config["test_size"])
        require(set(val.source_row)==set(data.iloc[vi].source_row), "Saved random split differs")
        validation_members.append(set(val.source_row))
        for name in config["models"]:
            pred = pd.read_csv(f"results/predictions/{name}_{seed}.csv")
            require(set(pred.source_row)==set(val.source_row), "Predicted members differ from validation")
            truth = data.set_index("source_row").loc[pred.source_row,"class"].to_numpy()
            require(np.array_equal(truth,pred["class"].to_numpy()), "Prediction truth labels differ")
            proba = pred[[f"p_{c}" for c in CLASSES]].to_numpy()
            require(np.isfinite(proba).all() and (proba>=0).all() and (proba<=1).all(), "Invalid probabilities")
            np.testing.assert_allclose(proba.sum(axis=1),1,atol=1e-6)
            require(np.array_equal(np.asarray(CLASSES)[proba.argmax(1)],pred.predicted_class), "Label / argmax mismatch")
            row=metrics[(metrics.model==name)&(metrics.seed==seed)].iloc[0]
            for column,value in [("accuracy",accuracy_score(truth,pred.predicted_class)),
                    ("macro_f1",f1_score(truth,pred.predicted_class,average="macro")),
                    ("balanced_accuracy",balanced_accuracy_score(truth,pred.predicted_class))]:
                require(abs(row[column]-value)<1e-12, "Saved metrics differ from independent recomputation")
            cm=confusion_matrix(truth,pred.predicted_class,labels=CLASSES)
            np.testing.assert_array_equal(cm,details[name,seed]["confusion_matrix"])
    for name,group in metrics.groupby("model"):
        require(abs(group.accuracy.mean()-summary.loc[name,"accuracy_mean"])<1e-12,"Incorrect mean")
        require(abs(group.accuracy.std(ddof=1)-summary.loc[name,"accuracy_std"])<1e-12,"Incorrect sample SD")
    seed=config["seeds"][0]
    train_ix,val_ix=outer_split(data,seed,config["test_size"])
    torch.set_num_threads(config["threads"])
    ckpt=torch.load(f"artifacts/mlp_{seed}.pt",map_location="cpu",weights_only=True)
    pre=joblib.load(f"artifacts/mlp_{seed}_preprocessor.joblib")
    model=MLP(ckpt["n_features"],ckpt["hidden"],ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    # Drop the label entirely to demonstrate inference doesn't need it.
    x=data.iloc[val_ix].drop(columns="class")
    actual=probabilities(model,pre.transform(x))
    saved=pd.read_csv(f"results/predictions/mlp_{seed}.csv")
    np.testing.assert_array_equal(saved.source_row,data.iloc[val_ix].source_row)
    np.testing.assert_allclose(actual,saved[[f"p_{c}" for c in CLASSES]].to_numpy(),rtol=1e-6,atol=1e-7)
    result={"verified_at_utc":utc_now(),"model_runs_checked":len(metrics),"predictions_checked":int(metrics.validation_rows.sum()),
        "unique_validation_objects_across_seeds":len(set.union(*validation_members)),
        "data_hash_matches":True,"object_leakage":False,"metrics_recomputed_from_predictions":True,
        "checkpoint_matches_saved_predictions":True,"inference_without_class_label":True,
        "training_source_sha256":{str(p):sha256(p) for p in Path("src/sdss_classifier").glob("*.py")}}
    if retrain_check:
        start=time.perf_counter()
        y=pd.Categorical(data["class"],categories=CLASSES).codes.astype(np.int64)
        trained,new_pre,training=fit_mlp(data.iloc[train_ix],y[train_ix],seed,config)
        reproduced=probabilities(trained,new_pre.transform(x))
        max_difference=float(np.max(np.abs(reproduced-actual)))
        np.testing.assert_allclose(reproduced,actual,rtol=0,atol=1e-7)
        result["retrain_check"]={"seed":seed,"max_probability_difference":max_difference,
            "selected_epoch":training["best_epoch"],"seconds":time.perf_counter()-start}
    write_json("results/verification.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--retrain-check",action="store_true")
    verify(parser.parse_args().retrain_check)
