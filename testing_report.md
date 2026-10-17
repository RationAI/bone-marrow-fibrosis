# Local ReportFast test

Verified the background and all five clean-fibre category TIFFs for **KD133_MF3**, prediction export `e61528ae02e44f2282f71c8d53b4d626`.

Run this to create `/home/jovyan/bone-marrow-fibrosis/report.html` locally:

```bash
cd /home/jovyan/bone-marrow-fibrosis

fibre_export=/mnt/projects/bone_marrow_fibrosis/fibres_predictions/KD133_MF3/e61528ae02e44f2282f71c8d53b4d626

.venv/bin/python -B -m postprocessing.fibres_reporting \
  --background /mnt/projects/bone_marrow_fibrosis/fibres_val_lvl1/20260923T093716Z_cd936163/slides/KD133_MF3/level_1/52fd9c77a58f4f3ebe8ea0c3568616e9/patch/KD133_MF3.tiff \
  --layer "$fibre_export/MF0-MF1/KD133_MF3.tiff" 'Clean fibres - predicted MF0-MF1' '#3498db' \
  --layer "$fibre_export/MF1/KD133_MF3.tiff" 'Clean fibres - predicted MF1' '#2ecc71' \
  --layer "$fibre_export/MF2/KD133_MF3.tiff" 'Clean fibres - predicted MF2' '#f1c40f' \
  --layer "$fibre_export/MF2-MF3/KD133_MF3.tiff" 'Clean fibres - predicted MF2-MF3' '#e67e22' \
  --layer "$fibre_export/MF3/KD133_MF3.tiff" 'Clean fibres - predicted MF3' '#e74c3c' \
  --title 'KD133_MF3 | Original: MF3 | Predicted: MF3 (tile majority)' \
  --opacity 0.55 \
  --visible true \
  --xopat-base-url 'https://xopat.rationai.cloud.trusted.e-infra.cz/v3/' \
  --xopat-wsi-base-url 'https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/' \
  --xopat-image-protocol '' \
  --xopat-mount-root /mnt \
  --output report.html
```

Resolved values, explicitly pinned by the command:

```text
XOPAT_BASE_URL=https://xopat.rationai.cloud.trusted.e-infra.cz/v3/
XOPAT_WSI_BASE_URL=https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/
XOPAT_IMAGE_PROTOCOL=None
XOPAT_MOUNT_ROOT=/mnt
```

The empty protocol argument becomes `None`, leaving protocol selection to the viewer deployment.

The command has not been executed. The standalone command generates local HTML without initializing MLflow or publishing anything.
