from __future__ import annotations
import argparse
from .io import read_json


def main():
    parser = argparse.ArgumentParser(description="SDSS DR18 reproducible classification assignment")
    parser.add_argument("--config", default="config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    sub.add_parser("explore")
    sub.add_parser("train")
    sub.add_parser("external")
    sub.add_parser("report")
    sub.add_parser("run")
    pred = sub.add_parser("predict")
    pred.add_argument("--input", required=True)
    pred.add_argument("--checkpoint", default="artifacts/mlp_42.pt")
    pred.add_argument("--output", default="results/predictions/new_objects.csv")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command in ["download", "run"]:
        from .data import download_data
        print(download_data(config["data"]))
    if args.command in ["explore", "run"]:
        from .analysis import explore
        print(explore(config["data"]))
    if args.command in ["train", "run"]:
        from .experiment import run_experiments
        from .analysis import plot_results
        print(run_experiments(config).to_string(index=False))
        plot_results()
    if args.command in ["external", "run"]:
        from .external import fetch_images
        records = fetch_images(config["data"])
        print(f"SDSS cutouts fetched: {sum(r['status']=='ok' for r in records)}/{len(records)}")
    if args.command in ["report", "run"]:
        from .report import build_report
        print(build_report())
    if args.command == "predict":
        from .experiment import predict_csv
        result = predict_csv(args.input, args.checkpoint, args.output)
        print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
