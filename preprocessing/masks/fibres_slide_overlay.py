"""Recompute one slide using the existing pipeline and export aligned TIFF layers.

Run from the repository root; --pipeline can point to the server's renamed script.
No report/xOpat registration is performed. TIFF layers and a preview go to MLflow.
"""
import argparse
import concurrent.futures
import importlib.util
import json
import gc
import multiprocessing
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import openslide
import pandas as pd
import pyvips
from omegaconf import OmegaConf
from PIL import Image

_pipeline = None


def init_worker(pipeline_path):
    global _pipeline
    spec = importlib.util.spec_from_file_location("overlay_segmentation", pipeline_path)
    _pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_pipeline)
    _pipeline.init_worker()


def process(task, params):
    if params.get("morphology_mode", "reference") != "reference" and not hasattr(_pipeline, "fast_hsb_masks"):
        raise ValueError("This pipeline does not support optimized morphology")
    return _pipeline.process_single_tile(task, params)


def paste_union(canvas, patch, x, y):
    """Clip edge tiles and merge overlapping binary masks without erasing fibres."""
    h, w = patch.shape
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(canvas.shape[1], x + w), min(canvas.shape[0], y + h)
    if x1 >= x2 or y1 >= y2:
        return
    target = canvas[y1:y2, x1:x2]
    np.maximum(target, patch[y1-y:y2-y, x1-x:x2-x], out=target)


def write_tiff(image, path, mpp_x, mpp_y, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = image.copy(xres=1000 / mpp_x, yres=1000 / mpp_y)
    image.tiffsave(str(path), tile=True, pyramid=True, bigtiff=True,
                   compression="lzw", resunit="cm",
                   region_shrink="max" if binary else "mean")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocessing/fibres_and_bone_lvl2.yaml")
    parser.add_argument("--pipeline", default=str(Path(__file__).with_name("fibres_and_bone_lvl2.py")))
    parser.add_argument("--slide", default="KD112_MF1")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--compute-descriptors", action="store_true",
                        help="Save tile descriptors alongside masks for later modelling")
    parser.add_argument("--out-dir", default="outputs/fibres_slide_overlay",
                        help="Output root; slide/level_<level>/<MLflow run ID> is appended")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--parent-run-id", default=None, help="Group this slide under a batch MLflow run")
    parser.add_argument("--tissue-min", type=float, default=None,
                        help="Optional tissue_roi_percentage cutoff; default uses all stored tiles to reproduce prior runs")
    parser.add_argument("--skip-tiff-upload", action="store_true",
                        help="Keep TIFFs on shared storage; upload diagnostics/preview only")
    parser.add_argument("--scratch-dir", default=None,
                        help="Optional fast local disk for temporary canvases (needs ~2*width*height bytes)")
    parser.add_argument("--profile-only", action="store_true",
                        help="Measure tile processing without allocating whole-slide canvases or writing TIFFs")
    parser.add_argument("--morphology-mode", choices=("reference", "optimized", "verify"), default="reference",
                        help="Level-1 HSB/bone optimization; verify compares both masks pixel by pixel")
    parser.add_argument("--tile-limit", type=int, default=None,
                        help="Limit tiles for --profile-only; full exports always process all selected tiles")
    args = parser.parse_args()
    if args.tile_limit is not None and (args.tile_limit < 1 or not args.profile_only):
        parser.error("--tile-limit must be positive and requires --profile-only")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.tissue_min is not None and not 0 <= args.tissue_min <= 1:
        parser.error("--tissue-min must be in [0,1]")
    pipeline = Path(args.pipeline).resolve()
    if not pipeline.is_file():
        parser.error(f"Pipeline not found: {pipeline}")
    cfg = OmegaConf.load(args.config)
    params = OmegaConf.to_container(cfg.params, resolve=True)
    params["morphology_mode"] = args.morphology_mode
    if params["coordinate_level"] != 0 or params["coordinate_origin"] != "top_left":
        parser.error("This exporter requires level-0 top_left tiling coordinates")
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(cfg.metadata.experiment_name)
    run_tags = {"mlflow.parentRunId": args.parent_run_id} if args.parent_run_id else {}
    with mlflow.start_run(run_name=f"Fibres overlay {args.slide} level {params['level']}", tags=run_tags) as run:
        slides = pd.read_parquet(mlflow.artifacts.download_artifacts(cfg.slides_uri))
        matches = slides[slides.path.map(lambda p: Path(p).stem == args.slide)]
        if len(matches) != 1:
            raise ValueError(f"Expected one slide named {args.slide}, found {len(matches)}")
        row = matches.iloc[0]
        tiles = pd.read_parquet(mlflow.artifacts.download_artifacts(cfg.tiles_uri))
        tiles = tiles[tiles.slide_id == row.id].copy()
        original_count = len(tiles)
        if args.tissue_min is not None:
            column = "tissue_roi_percentage"
            if column not in tiles:
                raise ValueError(f"Missing {column}; refusing to silently skip the requested filter")
            values = pd.to_numeric(tiles[column], errors="raise")
            if values.isna().any() or not values.between(0, 1).all():
                raise ValueError("Invalid tissue coverage values")
            tiles = tiles[values > args.tissue_min]
        if args.tile_limit is not None:
            tiles = tiles.head(args.tile_limit)
        if tiles.empty:
            raise ValueError("No tiles selected")
        level = int(params["level"])
        with openslide.OpenSlide(str(row.path)) as slide:
            width, height = slide.level_dimensions[level]
            ds = float(slide.level_downsamples[level])
            mx = float(slide.properties["openslide.mpp-x"]) * ds
            my = float(slide.properties["openslide.mpp-y"]) * ds
        out = Path(args.out_dir).resolve() / args.slide / f"level_{level}" / run.info.run_id
        out.mkdir(parents=True, exist_ok=False)
        print(f"Output directory: {out}", flush=True)
        print(f"Slide={args.slide}, tiles={len(tiles)}, level={level}, dimensions={width}x{height}, MPP={mx},{my}", flush=True)
        export_timings = {}
        metadata = dict(slide_path=str(row.path), slide_id=str(row.id), level=level,
                        run_id=run.info.run_id, output_dir=str(out),
                        width=width, height=height, downsample=ds, mpp_x=mx, mpp_y=my,
                        tiles_before_filter=original_count, selected_tiles=len(tiles),
                        tissue_min=args.tissue_min, params=params.copy(), workers=args.workers,
                        profile_only=args.profile_only, tile_limit=args.tile_limit,
                        tiff_upload=not args.skip_tiff_upload and not args.profile_only,
                        coverage="255 = successful tile rectangle, 0 = not successfully analysed",
                        mask="255 = clean fibres, 0 = no fibres or not analysed; consult coverage")
        diagnostics, errors, descriptors = [], [], []
        counts = dict(ok=0, skipped=0, error=0)
        # Network filesystems can retain open files as .nfs* entries. Cleanup
        # must not prevent uploading already exported results.
        scratch = Path(args.scratch_dir).resolve() if args.scratch_dir else out
        scratch.mkdir(parents=True, exist_ok=True)
        allocation_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="overlay_", dir=scratch, ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            masks = coverage = None
            if not args.profile_only:
                masks = np.memmap(tmp / "mask.raw", mode="w+", dtype=np.uint8, shape=(height, width))
                coverage = np.memmap(tmp / "coverage.raw", mode="w+", dtype=np.uint8, shape=(height, width))
                masks[:] = 0
                coverage[:] = 0
            export_timings["canvas_initialization_seconds"] = time.perf_counter() - allocation_started
            # The level-1 pipeline supports direct array return and can skip unused
            # descriptors. Older pipelines ignore these options and use PNG fallback.
            params["return_clean_mask"] = True
            params["compute_descriptors"] = args.compute_descriptors
            metadata["compute_descriptors"] = args.compute_descriptors
            params["clean_fibres_png_dir"] = str(tmp / "tiles")
            tasks = iter(dict(slide_id=str(row.id), path=str(row.path), x=float(t.x),
                              y=float(t.y), tile_index=i)
                         for i, t in enumerate(tiles.itertuples(index=False)))
            started = time.perf_counter()
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker, initargs=(str(pipeline),),
            ) as pool:
                pending = set()
                def submit_next():
                    task = next(tasks, None)
                    if task is not None:
                        pending.add(pool.submit(process, task, params))
                for _ in range(args.workers * 2):
                    submit_next()
                while pending:
                    done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        result = future.result()
                        counts[result["status"]] += 1
                        if "diagnostic" in result:
                            diagnostics.append({**result["diagnostic"], **result.get("timings", {})})
                        if result["status"] == "error":
                            errors.append(result["error"])
                            print(result["error"], flush=True)
                        elif result["status"] == "ok":
                            if args.compute_descriptors:
                                descriptor = result["result"]
                                if "fiber_ratio" not in descriptor:
                                    raise RuntimeError("Pipeline did not return requested descriptors")
                                descriptors.append({"slide_stem": args.slide, **descriptor})
                            path = Path(result["png_path"]) if result.get("png_path") else None
                            patch = result.get("clean_mask")
                            if patch is None and path is None:
                                raise RuntimeError("Pipeline must return a clean mask or PNG")
                            if not args.profile_only:
                                stitch_started = time.perf_counter()
                                if patch is None:
                                    with Image.open(path) as image:
                                        patch = np.asarray(image.convert("L"))
                                else:
                                    patch = np.asarray(patch, dtype=np.uint8) * 255
                                d = result["diagnostic"]
                                x, y = round(d["read_x0"] / ds), round(d["read_y0"] / ds)
                                paste_union(masks, patch, x, y)
                                paste_union(coverage, np.full(patch.shape, 255, dtype=np.uint8), x, y)
                                export_timings["stitch_seconds"] = export_timings.get("stitch_seconds", 0.0) + time.perf_counter() - stitch_started
                            if path is not None:
                                path.unlink()
                        n = sum(counts.values())
                        if n % 10 == 0 or n == len(tiles):
                            print(f"Processed {n}/{len(tiles)} {counts}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
                        submit_next()
            export_timings["tile_processing_wall_seconds"] = time.perf_counter() - started
            pd.DataFrame(diagnostics).to_csv(out / "tile_diagnostics.csv", index=False)
            if args.compute_descriptors:
                descriptor_columns = ["slide_stem", "slide_id", "x", "y", "level", "downsample",
                    "scale_ratio", "size_px", "read_x0", "read_y0", "mpp", "valid_tissue_area",
                    "valid_tissue_area_um2", "fiber_ratio", "skeleton_length", "intersections",
                    "max_component_size", "median_component_size"]
                pd.DataFrame(descriptors, columns=descriptor_columns).sort_values(
                    ["slide_id", "x", "y"]).to_csv(out / "descriptors.csv", index=False)
                mlflow.log_artifact(str(out / "descriptors.csv"), artifact_path="overlay")
            pd.DataFrame(errors, columns=["slide_id", "path", "x", "y", "stage", "error_type", "message", "traceback"]).to_csv(out / "tile_errors.csv", index=False)
            metadata.update(counts=counts)
            (out / "geometry.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            for name in ("geometry.json", "tile_diagnostics.csv", "tile_errors.csv"):
                mlflow.log_artifact(str(out / name), artifact_path="overlay")
            if args.profile_only:
                export_timings["summed_worker_seconds"] = {
                    key: sum(float(d.get(key, 0)) for d in diagnostics)
                    for key in sorted({k for d in diagnostics for k in d if k.endswith("_seconds")})
                }
                (out / "timings.json").write_text(json.dumps(export_timings, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(out / "timings.json"), artifact_path="overlay")
                print(f"Profile finished: {out}\n{json.dumps(export_timings, indent=2)}", flush=True)
                if errors or not counts["ok"]:
                    raise RuntimeError("Profile contains errors or no successful tiles; see diagnostics")
                return
            if not counts["ok"]:
                del masks, coverage
                raise RuntimeError("No successful tiles; diagnostics saved, no overlay exported")
            export_started = time.perf_counter()
            masks.flush()
            coverage.flush()
            mask_image = pyvips.Image.rawload(str(tmp / "mask.raw"), width, height, 1)
            coverage_image = pyvips.Image.rawload(str(tmp / "coverage.raw"), width, height, 1)
            print("Writing aligned pyramidal TIFFs...", flush=True)
            background = pyvips.Image.openslideload(str(row.path), level=level).flatten(background=[255, 255, 255])
            if (background.width, background.height) != (width, height):
                raise ValueError("Background dimensions differ from OpenSlide mask grid")
            for folder, image, binary in (("patch", background, False), ("mask", mask_image, True), ("coverage", coverage_image, True)):
                tiff_started = time.perf_counter()
                print(f"Writing {folder} TIFF...", flush=True)
                write_tiff(image, out / folder / f"{args.slide}.tiff", mx, my, binary)
                export_timings[f"{folder}_tiff_seconds"] = time.perf_counter() - tiff_started
                print(f"{folder} TIFF done in {export_timings[f'{folder}_tiff_seconds']:.1f}s", flush=True)
            # Downsample only the preview; TIFF layers retain the selected resolution.
            preview_rgb = background.thumbnail_image(1800)
            small_mask = mask_image.resize(preview_rgb.width / width, vscale=preview_rgb.height / height, kernel="nearest")
            overlay = (small_mask > 0).ifthenelse(preview_rgb * 0.4 + [0, 153, 0], preview_rgb).cast("uchar")
            overlay.pngsave(str(out / "overlay_preview.png"))
            export_timings["tiff_and_preview_seconds"] = time.perf_counter() - export_started
            # Release raw-file references before temporary directory cleanup.
            del image, mask_image, coverage_image, small_mask, overlay, masks, coverage
            gc.collect()
        if tmp.exists():
            print(f"Temporary files remain at {tmp}; continuing with artifact upload.", flush=True)
        upload_started = time.perf_counter()
        if not args.skip_tiff_upload:
            for folder in ("patch", "mask", "coverage"):
                print(f"Uploading {folder} TIFF to MLflow...", flush=True)
                mlflow.log_artifacts(str(out / folder), artifact_path=f"overlay/{folder}")
        mlflow.log_artifact(str(out / "overlay_preview.png"), artifact_path="overlay")
        export_timings["artifact_upload_seconds"] = time.perf_counter() - upload_started
        (out / "timings.json").write_text(json.dumps(export_timings, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(out / "timings.json"), artifact_path="overlay")
        print(f"Timings: {export_timings}", flush=True)
        print(f"Finished: {out}\nMLflow run: {mlflow.active_run().info.run_id}", flush=True)
        if errors:
            raise RuntimeError("Overlay is partial: some tiles failed; see tile_errors.csv")


if __name__ == "__main__":
    main()
