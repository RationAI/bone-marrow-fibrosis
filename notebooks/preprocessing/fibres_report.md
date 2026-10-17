# Run the fibre overlay report from the VS Code terminal

New exports use `<out-dir>/<slide>/level_<level>/<MLflow run ID>/` to preserve
earlier results, including repeated runs at the same level. The exporter prints
the exact `Output directory` and saves it in `geometry.json`. Filenames remain
identical across `patch`, `mask`, and `coverage` so report pairing still works.
The paths below describe older exports.

For a new KD115_MF2-MF3 level-1 export, use the printed directory:

```bash
.venv/bin/python -m report --config-dir "$PWD/configs" +preprocessing=fibres_xopat_lvl1 user=adryana-kachalavova overlay_dir=/absolute/path/from/export/log
```

The default `overlay_dir` in that config still points to the existing legacy
export. For other slides or levels, also adjust the report title, metadata,
background layer name and both globs.

The level-0 and level-1 descriptor scripts also create a unique subdirectory
under their configured `out_dir` for every invocation, and save its resolved
path in `resolved_config.yaml`. This isolates PNG masks and CSV outputs.

Use the VS Code terminal connected to the existing JupyterHub/server environment
where the report package is installed in the project's `.venv`.
The local Windows checkout cannot access these server paths.

Keep `configs/preprocessing/fibres_xopat.yaml` in the server checkout and run
from its repository root. The config explicitly defines the MLflow storer,
metadata, tracking URI and image layers using the previously working report's
schema. It does not depend on `~/report_conf` or run segmentation.

The new config expects these files on the shared storage:

```text
/mnt/projects/bone_marrow_fibrosis/fibres_slide_overlay/KD112_MF1/patch/KD112_MF1.tiff
/mnt/projects/bone_marrow_fibrosis/fibres_slide_overlay/KD112_MF1/mask/KD112_MF1.tiff
```

If the exporter wrote them under the repository's `outputs/`, copy the two TIFFs
there first (existing destination files are preserved):

```bash
mkdir -p /mnt/projects/bone_marrow_fibrosis/fibres_slide_overlay/KD112_MF1/{patch,mask}
cp -n outputs/fibres_slide_overlay/KD112_MF1/patch/KD112_MF1.tiff /mnt/projects/bone_marrow_fibrosis/fibres_slide_overlay/KD112_MF1/patch/
cp -n outputs/fibres_slide_overlay/KD112_MF1/mask/KD112_MF1.tiff /mnt/projects/bone_marrow_fibrosis/fibres_slide_overlay/KD112_MF1/mask/
```

This location follows the shared project directory from the earlier patch report.
Confirm that the central WSI service exposes this directory too; a local file's
existence alone does not establish viewer access. If it uses a different shared
directory, change both `source_dir` values accordingly.

Inspect Hydra composition without creating a report:

```bash
.venv/bin/python -m report --config-dir "$PWD/configs" +preprocessing=fibres_xopat user=adryana-kachalavova --cfg job --resolve
```

Check that `reporter.save` contains `report.save.MLFlowReportStorer` and that
metadata identifies the intended experiment. Then run:

```bash
.venv/bin/python -m report --config-dir "$PWD/configs" +preprocessing=fibres_xopat user=adryana-kachalavova
```

Open the resulting HTML report in its configured MLflow destination, then its
xOpat link. The expected view is the exported level-2 background with green
fibres. The report uses the same MLflow storer as the earlier working patch report.
No local xOpat notebook server is needed.

For another slide, update the title, both source directories and both globs in
`configs/preprocessing/fibres_xopat.yaml`. Keep background and mask filenames
identical so the report can pair them. Use a new output directory for a new
segmentation result to avoid inadvertently viewing an older TIFF.
