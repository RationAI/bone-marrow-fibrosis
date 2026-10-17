"""Train a tile classifier from train descriptors only; MF ranges are distinct classes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from collections import Counter

FEATURES = ["fiber_ratio", "skeleton_length", "intersections",
            "max_component_size", "median_component_size"]


def label_from_stem(stem):
    match = re.fullmatch(r".+_(MF([0-3])(?:-MF([0-3]))?)", stem)
    if not match or (match[3] is not None and int(match[3]) <= int(match[2])):
        raise ValueError(f"Invalid MF label in slide name: {stem}")
    return match[1]


def load_training_data(csv_path, slides_file):
    expected = {Path(line.strip()).stem for line in Path(slides_file).read_text(encoding="utf-8-sig").splitlines()
                if line.strip() and not line.lstrip().startswith("#")}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not expected:
        raise ValueError("Empty descriptors or train selection")
    actual = {r["slide_stem"] for r in rows}
    if actual != expected:
        raise ValueError(f"Train selection mismatch: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}")
    X, y, seen, ids = [], [], set(), {}
    for row in rows:
        stem, slide_id = row["slide_stem"], row["slide_id"]
        if slide_id in ids and ids[slide_id] != stem:
            raise ValueError("Slide ID maps to multiple names")
        ids[slide_id] = stem
        key = (slide_id, float(row["x"]), float(row["y"]), int(row["level"]))
        if not all(math.isfinite(v) for v in key[1:]) or key in seen:
            raise ValueError(f"Invalid/duplicate tile: {key}")
        seen.add(key)
        values = [float(row[name]) for name in FEATURES]
        if not all(math.isfinite(v) and v >= 0 for v in values) or values[0] > 1:
            raise ValueError(f"Invalid descriptor values: {key}")
        X.append(values)
        y.append(label_from_stem(stem))
    if len(set(y)) < 2:
        raise ValueError("Need at least two classes")
    return rows, X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-id", default="953ca2632b76492ba02146a9cc94fe51")
    parser.add_argument("--descriptors", help="Optional local CSV instead of downloading from source run")
    parser.add_argument("--train-slides", default="configs/preprocessing/train_slides.txt")
    parser.add_argument("--tracking-uri", default="http://mlflow.rationai-mlflow:5000/")
    parser.add_argument("--experiment", default="HEM Bone Marrow Fibrosis")
    parser.add_argument("--out-dir", default="outputs/fibres_decision_tree")
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    args = parser.parse_args()
    if args.max_depth < 1 or args.min_samples_leaf < 1:
        parser.error("Tree depth and leaf sample count must be positive")
    import mlflow
    import mlflow.sklearn
    import numpy as np
    import sklearn
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(args.tracking_uri)
    source_uri = f"runs:/{args.source_run_id}/batch/all_descriptors.csv"
    if args.descriptors:
        csv_path = args.descriptors
        source = str(Path(csv_path).resolve())
    else:
        source_run = mlflow.get_run(args.source_run_id)
        if source_run.data.tags.get("dataset_split") != "train":
            raise ValueError("Source run must be tagged dataset_split=train")
        csv_path = mlflow.artifacts.download_artifacts(artifact_uri=source_uri)
        source = source_uri
    rows, X, y = load_training_data(csv_path, args.train_slides)
    X = np.asarray(X, dtype=np.float64)
    counts = dict(sorted(Counter(y).items()))
    print(f"Training tiles={len(rows)}, slides={len({r['slide_stem'] for r in rows})}, classes={counts}", flush=True)
    # Fixed baseline settings; no validation data or tuning on training accuracy.
    model = DecisionTreeClassifier(max_depth=args.max_depth, min_samples_leaf=args.min_samples_leaf,
                                   class_weight="balanced", random_state=42)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="Tile decision tree - MF categories - train") as run:
        out = Path(args.out_dir).resolve() / run.info.run_id
        out.mkdir(parents=True, exist_ok=False)
        mlflow.set_tags({"dataset_split": "train", "label_source": "slide_filename_weak_labels",
                         "evaluation": "training_resubstitution_only", "source_descriptors": source})
        mlflow.log_params({"max_depth": args.max_depth, "min_samples_leaf": args.min_samples_leaf,
                           "class_weight": "balanced", "random_state": 42,
                           "features": ",".join(FEATURES), "training_tiles": len(rows),
                           "training_slides": len({r['slide_stem'] for r in rows})})
        model.fit(X, y)
        predicted, probabilities = model.predict(X), model.predict_proba(X)
        metrics = {"train_accuracy": accuracy_score(y, predicted),
                   "train_balanced_accuracy": balanced_accuracy_score(y, predicted)}
        mlflow.log_metrics(metrics)
        metadata = {"features": FEATURES, "classes": model.classes_.tolist(), "class_counts": counts,
            "source": source, "source_csv_sha256": hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
            "sklearn_version": sklearn.__version__, "parameters": model.get_params(),
            "label_policy": "Exact MF suffix; ranges are separate nominal classes; all tiles inherit slide label",
            "evaluation": "Training resubstitution only, not held-out performance",
            "mpp_values": sorted({float(r['mpp']) for r in rows}),
            "training_slides": sorted({r['slide_stem'] for r in rows}), "metrics": metrics}
        (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (out / "classification_report_train.json").write_text(json.dumps(
            classification_report(y, predicted, output_dict=True, zero_division=0), indent=2), encoding="utf-8")
        (out / "tree_rules.txt").write_text(export_text(model, feature_names=FEATURES, max_depth=args.max_depth), encoding="utf-8")
        joblib.dump({"model": model, "features": FEATURES, "metadata": metadata}, out / "model.joblib")
        with (out / "train_tile_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = list(rows[0]) + ["reference_label", "predicted_label"] + ["prob_" + c for c in model.classes_]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row, truth, prediction, proba in zip(rows, y, predicted, probabilities):
                writer.writerow({**row, "reference_label": truth, "predicted_label": prediction,
                                 **dict(zip(["prob_" + c for c in model.classes_], proba))})
        with (out / "confusion_matrix_train.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reference/predicted", *model.classes_])
            for category, values in zip(model.classes_, confusion_matrix(y, predicted, labels=model.classes_)):
                writer.writerow([category, *values])
        fig, ax = plt.subplots(figsize=(28, 14))
        plot_tree(model, feature_names=FEATURES, class_names=model.classes_.tolist(),
                  filled=True, rounded=True, fontsize=7, ax=ax)
        fig.savefig(out / "tree.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifacts(str(out), artifact_path="decision_tree")
        mlflow.log_artifact(str(csv_path), artifact_path="training_data")
        mlflow.log_artifact(args.train_slides, artifact_path="training_data")
        mlflow.log_artifact(__file__, artifact_path="source_code")
        mlflow.sklearn.log_model(model, artifact_path="model", signature=infer_signature(X, predicted), input_example=X[:3])
        print(f"Output directory: {out}\nMLflow run: {run.info.run_id}\nTraining-only metrics: {metrics}", flush=True)


if __name__ == "__main__":
    main()
