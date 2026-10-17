"""Export only slides listed in a TXT or CSV, sequentially with a shared worker budget."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from uuid import uuid4


FEATURES = ("fiber_ratio", "skeleton_length", "intersections",
            "max_component_size", "median_component_size")


def read_slide_paths(filename):
    """Read one path per TXT line, or the first slide_path column of a CSV."""
    with Path(filename).open(newline="", encoding="utf-8-sig") as handle:
        is_text = Path(filename).suffix.lower() == ".txt"
        if is_text:
            header = ["slide_path"]
            reader = ([line.strip()] for line in handle
                      if line.strip() and not line.lstrip().startswith("#"))
        else:
            reader = csv.reader(handle)
            header = next(reader, [])
            if not header or header[0] != "slide_path" or header.count("slide_path") != 1:
                raise ValueError("Selection CSV must start with a unique slide_path column")
        paths = []
        for line, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(header):
                warnings.warn(f"{filename}:{line}: malformed metadata columns; using only slide_path")
            path = row[0].strip()
            if not path or not path.lower().endswith((".mrxs", ".svs", ".tif", ".tiff", ".ndpi")):
                raise ValueError(f"Invalid slide_path at line {line}: {path!r}")
            if path in paths:
                raise ValueError(f"Duplicate slide_path: {path}")
            paths.append(path)
    if not paths:
        raise ValueError("Selection file contains no slides")
    return paths


def validate_selection(records, tile_ids, requested):
    """Require exactly one metadata match and stored tiles for every CSV path."""
    for path in requested:
        matches = [r for r in records if str(r["path"]) == path]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one metadata match for {path}, found {len(matches)}")
        if matches[0]["id"] not in tile_ids:
            raise ValueError(f"No stored tiles for requested slide: {path}")


def aggregate_slide(rows):
    """Tile-distribution summaries, not whole-slide topology or union areas."""
    if not rows:
        raise ValueError("No valid descriptor rows")
    result = {"valid_tiles": len(rows)}
    areas = [float(r["valid_tissue_area_um2"]) for r in rows]
    if sum(areas) <= 0:
        raise ValueError("No valid tissue area")
    result["tile_area_weighted_fiber_ratio"] = sum(
        float(r["fiber_ratio"]) * a for r, a in zip(rows, areas)) / sum(areas)
    for name in FEATURES:
        values = [float(r[name]) for r in rows]
        result[name + "_mean"] = statistics.mean(values)
        result[name + "_median"] = statistics.median(values)
    return result


def write_tables(batch, manifest):
    tile_rows, slide_rows = [], []
    for item in manifest["slides"]:
        if item["status"] != "complete":
            continue
        out = Path(item["output_dir"])
        with (out / "descriptors.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        label_match = re.search(r"MF[0-3](?:-MF[0-3])?", item["slide_stem"])
        label_text = label_match.group() if label_match else ""
        tile_rows.extend(rows)
        slide_rows.append({"slide_id": item["slide_id"], "slide_stem": item["slide_stem"],
            "label_from_filename": label_text, "output_dir": str(out),
            "selected_tiles": item["tiles"], **aggregate_slide(rows)})
    for filename, rows in (("all_descriptors.csv", tile_rows), ("slide_features.csv", slide_rows)):
        if rows:
            with (batch / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def log_batch(mlflow, batch, manifest):
    """Publish current aggregate tables and progress into the active parent run."""
    for name in ("manifest.json", "config.yaml", "selection.txt",
                 "all_descriptors.csv", "slide_features.csv"):
        path = batch / name
        if path.is_file():
            mlflow.log_artifact(str(path), artifact_path="batch")
    mlflow.log_metrics({"slides_" + status: sum(s["status"] == status for s in manifest["slides"])
                        for status in ("complete", "failed", "pending", "running")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocessing/fibres_and_bone_lvl1.yaml")
    parser.add_argument("--pipeline", default="preprocessing/masks/fibres_and_bone_lvl1.py")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train",
                        help="Dataset split label for the manifest and MLflow batch run")
    parser.add_argument("--slides-file", "--slides-csv", dest="slides_file",
                        default="configs/preprocessing/train_slides.txt",
                        help="TXT: one path per line; CSV: slide_path first column; only listed slides are processed")
    parser.add_argument("--expected-slides", type=int, default=None,
                        help="Optional extra check; otherwise the CSV determines the count")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tracking-uri", default="http://mlflow.rationai-mlflow:5000/")
    parser.add_argument("--resume", help="Previously printed Batch directory; retries incomplete slides")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    requested = read_slide_paths(args.slides_file)
    if args.expected_slides is not None and len(requested) != args.expected_slides:
        parser.error(f"Selection contains {len(requested)} slides, expected {args.expected_slides}")
    import mlflow
    import pandas as pd
    from omegaconf import OmegaConf

    mlflow.set_tracking_uri(args.tracking_uri)
    cfg = OmegaConf.load(args.config)
    slides = pd.read_parquet(mlflow.artifacts.download_artifacts(cfg.slides_uri))
    tiles = pd.read_parquet(mlflow.artifacts.download_artifacts(cfg.tiles_uri))
    if slides.id.duplicated().any() or not tiles.slide_id.isin(slides.id).all():
        raise ValueError("Slide IDs duplicated or tiles reference missing slides")
    validate_selection(slides.to_dict("records"), set(tiles.slide_id), requested)
    selected = slides[slides.path.astype(str).isin(requested)].copy()
    selected["stem"] = selected.path.map(lambda p: Path(str(p)).stem)
    all_stems = slides.path.map(lambda p: Path(str(p)).stem)
    if any(int((all_stems == stem).sum()) != 1 for stem in selected.stem):
        raise ValueError("Selected slide names are ambiguous in metadata")
    batch = Path(args.resume).resolve() if args.resume else Path(args.out_dir).resolve() / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    fingerprint = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                   for p in (args.config, args.pipeline, "preprocessing/masks/fibres_slide_overlay.py", args.slides_file)}
    fingerprint["slides_metadata"] = hashlib.sha256(
        pd.util.hash_pandas_object(slides, index=True).values.tobytes()).hexdigest()
    fingerprint["tiles_metadata"] = hashlib.sha256(
        pd.util.hash_pandas_object(tiles, index=True).values.tobytes()).hexdigest()
    entries = [{"slide_id": str(r.id), "slide_stem": r.stem,
                "tiles": int((tiles.slide_id == r.id).sum()), "status": "pending"}
               for r in selected.sort_values("stem").itertuples()]
    if args.resume:
        manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("dataset_split", "train") != args.split:
            raise ValueError("Cannot resume a batch with a different dataset split")
        if manifest["fingerprint"] != fingerprint or [(s["slide_id"], s["tiles"]) for s in manifest["slides"]] != [(s["slide_id"], s["tiles"]) for s in entries]:
            raise ValueError("Inputs/code changed; start a new batch")
    else:
        batch.mkdir(parents=True, exist_ok=False)
        manifest = {"fingerprint": fingerprint, "slides": entries, "workers": args.workers,
                    "dataset_split": args.split,
                    "selection_file": str(Path(args.slides_file).resolve()), "selection_paths": requested}
        (batch / "selection.txt").write_text("\n".join(requested) + "\n", encoding="utf-8")
        OmegaConf.save(cfg, batch / "config.yaml", resolve=True)
    def save():
        temporary = batch / "manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(batch / "manifest.json")
    save()
    mlflow.set_experiment(cfg.metadata.experiment_name)
    with mlflow.start_run(run_id=manifest.get("mlflow_run_id"),
                          run_name=f"{args.split.capitalize()} fibres level {cfg.params.level} - {len(entries)} slides") as parent:
        manifest["mlflow_run_id"] = parent.info.run_id
        save()
        mlflow.set_tags({"batch_directory": str(batch), "dataset_split": args.split})
        mlflow.log_params({"selected_slides": len(entries),
                           "selected_tiles": sum(s["tiles"] for s in entries),
                           "level": int(cfg.params.level), "morphology_mode": "reference"})
        log_batch(mlflow, batch, manifest)
        print(f"Batch MLflow run: {parent.info.run_id}", flush=True)
        print(f"Batch directory: {batch}\nSlides={len(entries)}, tiles={sum(s['tiles'] for s in entries)}", flush=True)
        for index, item in enumerate(manifest["slides"], 1):
            if item["status"] == "complete":
                continue
            item["status"] = "running"
            save()
            print(f"[{index}/{len(entries)}] {item['slide_stem']}, tiles={item['tiles']}", flush=True)
            log = batch / f"{index:02d}.log"
            command = [sys.executable, "-u", "-m", "preprocessing.masks.fibres_slide_overlay",
                "--config", args.config, "--pipeline", args.pipeline, "--slide", item["slide_stem"],
                "--workers", str(args.workers), "--compute-descriptors", "--skip-tiff-upload",
                "--morphology-mode", "reference", "--out-dir", str(batch / "slides"),
                "--tracking-uri", args.tracking_uri,
                "--parent-run-id", manifest["mlflow_run_id"]]
            with log.open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            item["status"] = "failed"
            item["log"] = str(log)
            if result.returncode == 0:
                matches = re.findall(r"^Output directory: (.+)$", log.read_text(encoding="utf-8"), re.MULTILINE)
                if len(matches) == 1:
                    out = Path(matches[0].strip())
                    required = [out / "descriptors.csv"] + [out / folder / (item["slide_stem"] + ".tiff") for folder in ("patch", "mask", "coverage")]
                    if all(p.is_file() for p in required):
                        item.update(status="complete", output_dir=str(out), mlflow_run_id=out.name)
            save()
            write_tables(batch, manifest)
            log_batch(mlflow, batch, manifest)
            print(f"{item['slide_stem']}: {item['status']}; log={log}", flush=True)
        if any(s["status"] != "complete" for s in manifest["slides"]):
            raise RuntimeError("Some slides failed; inspect manifest/logs and use --resume")
        print(f"All slides complete: {batch / 'slide_features.csv'}", flush=True)


if __name__ == "__main__":
    main()
