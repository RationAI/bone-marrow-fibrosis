"""Predict tile descriptors and colour only existing clean fibres for xOpat."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import tempfile

import numpy as np

from postprocessing.fibres_decision_tree import FEATURES, label_from_stem


def summarize(predictions):
    counts = dict(sorted(Counter(predictions).items()))
    if not counts:
        raise ValueError("No predictions")
    winners = [c for c, n in counts.items() if n == max(counts.values())]
    return {"predicted_label": winners[0] if len(winners) == 1 else "Tie: " + ", ".join(winners),
            "aggregation": "Unweighted majority of valid tiles; ties explicitly reported",
            "tile_counts": counts, "tile_fractions": {c: n / len(predictions) for c, n in counts.items()}}


def paint_tile(canvas, x, y, size, code):
    """Clip to slide bounds; caller sorts tiles to make overlap resolution stable."""
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(canvas.shape[1], x + size), min(canvas.shape[0], y + size)
    if x1 < x2 and y1 < y2:
        canvas[y1:y2, x1:x2] = code


def fibre_class_layer(class_map, clean_fibres, code):
    """Intersect a tile category with the native-resolution clean-fibre mask."""
    return (class_map == code) & (clean_fibres > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide-run-id", required=True)
    parser.add_argument("--model-run-id", default="3fc89034a99f4460be1afc95c9bdcd19")
    parser.add_argument("--tracking-uri", default="http://mlflow.rationai-mlflow:5000/")
    parser.add_argument("--experiment", default="HEM Bone Marrow Fibrosis")
    parser.add_argument("--out-dir", default="/mnt/projects/bone_marrow_fibrosis/fibres_predictions")
    parser.add_argument("--user", default="adryana-kachalavova")
    parser.add_argument("--skip-report", action="store_true", help="Export layers/config without running report")
    args = parser.parse_args()
    import mlflow
    import joblib
    import pandas as pd
    import pyvips
    import sklearn
    from report_fast import XopatEndpoint
    from postprocessing.fibres_reporting import build_report, publish_report, reporting_command

    mlflow.set_tracking_uri(args.tracking_uri)
    def download(run_id, artifact):
        return mlflow.artifacts.download_artifacts(artifact_uri=f"runs:/{run_id}/{artifact}")
    df = pd.read_csv(download(args.slide_run_id, "overlay/descriptors.csv"))
    geometry = json.loads(Path(download(args.slide_run_id, "overlay/geometry.json")).read_text())
    bundle = joblib.load(download(args.model_run_id, "decision_tree/model.joblib"))
    model, metadata = bundle["model"], bundle["metadata"]
    if bundle["features"] != FEATURES:
        raise ValueError("Model feature schema differs from this predictor")
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"Use training sklearn version {metadata['sklearn_version']}")
    if df.empty or df.slide_stem.nunique() != 1 or df.slide_id.nunique() != 1:
        raise ValueError("Expected descriptors of one nonempty slide")
    stem = str(df.slide_stem.iloc[0])
    if stem != Path(geometry["slide_path"]).stem or str(df.slide_id.iloc[0]) != str(geometry["slide_id"]):
        raise ValueError("Descriptors and geometry refer to different slides")
    if df.duplicated(["slide_id", "x", "y", "level"]).any():
        raise ValueError("Duplicate tiles")
    df = df.sort_values(["read_y0", "read_x0"]).reset_index(drop=True)
    X = df[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(X).all() or (X < 0).any() or (X[:, 0] > 1).any():
        raise ValueError("Invalid descriptors")
    coordinates = df[["read_x0", "read_y0", "size_px", "downsample", "mpp"]].to_numpy(float)
    if not np.isfinite(coordinates).all() or (df.size_px < 1).any() or (df.size_px % 1 != 0).any():
        raise ValueError("Invalid tile geometry")
    if not (df.level == geometry["level"]).all() or not np.allclose(df.downsample, geometry["downsample"]):
        raise ValueError("Tile resolution differs from slide geometry")
    training_mpp = metadata.get("mpp_values", [])
    if not training_mpp or any(not np.isclose(v, training_mpp, rtol=.01).any() for v in df.mpp):
        raise ValueError("MPP differs from training by over 1%; pixel descriptors need matching resolution")
    source_out = Path(geometry["output_dir"])
    background = source_out / "patch" / f"{stem}.tiff"
    if not background.is_file():
        raise FileNotFoundError(f"Shared background TIFF missing: {background}")
    fibres_path = source_out / "mask" / f"{stem}.tiff"
    if not fibres_path.is_file():
        raise FileNotFoundError(f"Clean-fibre TIFF missing: {fibres_path}")
    width, height = int(geometry["width"]), int(geometry["height"])
    bg = pyvips.Image.new_from_file(str(background))
    if (bg.width, bg.height) != (width, height):
        raise ValueError("Background dimensions differ from geometry")
    # Use base resolution; intersect before building the display pyramids.
    fibres = pyvips.Image.new_from_file(str(fibres_path), page=0)
    if (fibres.width, fibres.height) != (width, height) or fibres.bands != 1:
        raise ValueError("Clean-fibre TIFF must be single-band and match slide dimensions")
    # Label is used only for reporting, never passed to the model.
    reference = label_from_stem(stem)
    predictions = model.predict(X)
    proba = model.predict_proba(X)
    summary = {"slide_stem": stem, "original_label": reference, **summarize(predictions.tolist()),
        "model_run_id": args.model_run_id, "slide_run_id": args.slide_run_id,
        "seen_in_training": stem in metadata["training_slides"],
        "reference_present_in_model": reference in model.classes_,
        "overlap_policy": "Last tile in read_y0/read_x0 order wins; unpredicted areas remain 0",
        "clean_fibres_path": str(fibres_path),
        "layer_meaning": "Only clean-fibre pixels coloured by their tile's predicted category"}
    print(json.dumps(summary, indent=2), flush=True)
    classes = model.classes_.tolist()
    colors = ["#3498db", "#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#9b59b6", "#e84393"]
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"Tile predictions {stem}") as run:
        out = Path(args.out_dir).resolve() / stem / run.info.run_id
        out.mkdir(parents=True, exist_ok=False)
        mlflow.set_tags({"model_run_id": args.model_run_id, "slide_run_id": args.slide_run_id,
                         "original_label": reference, "predicted_label": summary["predicted_label"],
                         "seen_in_training": str(summary["seen_in_training"])})
        df["reference_label"] = reference
        df["predicted_label"] = predictions
        for i, category in enumerate(classes):
            df["prob_" + category] = proba[:, i]
        df.to_csv(out / "tile_predictions.csv", index=False)
        layers = []
        with tempfile.TemporaryDirectory(dir=out, prefix="canvas_", ignore_cleanup_errors=True) as tmp:
            raw = Path(tmp) / "classes.raw"
            canvas = np.memmap(raw, mode="w+", dtype=np.uint8, shape=(height, width))
            canvas[:] = 0
            codes = {c: i + 1 for i, c in enumerate(classes)}
            for row in df.itertuples():
                paint_tile(canvas, round(row.read_x0 / geometry["downsample"]),
                           round(row.read_y0 / geometry["downsample"]), int(row.size_px), codes[row.predicted_label])
            canvas.flush()
            del canvas
            image = pyvips.Image.rawload(str(raw), width, height, 1)
            # Independent binary layers preserve categorical values in pyramids.
            for i, category in enumerate(classes):
                folder = out / category
                folder.mkdir()
                print(f"Writing prediction layer {category}", flush=True)
                fibre_class_layer(image, fibres, codes[category]).copy(xres=1000 / geometry["mpp_x"],
                    yres=1000 / geometry["mpp_y"]).tiffsave(str(folder / f"{stem}.tiff"),
                    tile=True, pyramid=True, bigtiff=True, compression="lzw", resunit="cm", region_shrink="max")
                layers.append((str(folder / f"{stem}.tiff"),
                    f"Clean fibres - predicted {category}", colors[i % len(colors)]))
            del image
        title = f"{stem} | Original: {reference} | Predicted: {summary['predicted_label']} (tile majority)"
        description = json.dumps(summary)
        endpoint = XopatEndpoint.from_env()
        summary["output_dir"] = str(out)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for name in ("summary.json", "tile_predictions.csv"):
            mlflow.log_artifact(str(out / name), artifact_path="prediction")
        print(f"Prediction output: {out}\nPrediction MLflow run: {run.info.run_id}", flush=True)
    if args.skip_report:
        command = reporting_command(str(background), layers, title=title, endpoint=endpoint,
            output=str(out / "report.html"))
        print("Create report: " + shlex.join(command), flush=True)
    else:
        report = build_report(str(background), layers, title=title, endpoint=endpoint,
                              opacity=.55, visible=True)
        publish_report(report, tracking_uri=args.tracking_uri, experiment_name=args.experiment,
                       run_name=title, description=description, user=args.user)


if __name__ == "__main__":
    main()
