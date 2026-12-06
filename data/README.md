# Dataset

**Construction Site Safety, version 27** — Roboflow Universe Projects, licensed **CC BY 4.0**.
https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27

The images are not committed to this repository (about 150 MB). Only this README is tracked.

## Getting the data

Pick one:

1. **Download zip (simplest).** Export version 27 in **YOLOv8** format from the link above (*Download zip to computer*) and put the zip in this folder, next to the notebook, or (on Colab) in the *Files* panel or the top of Google Drive. The notebooks find it, extract it into `data/Construction-Site-Safety-27/` (`/content/data/` on Colab) and use it. `DATASET_ZIP` can point to the zip explicitly.
2. **Manual extraction.** Extract the zip here, so this path exists:

   ```
   data/Construction-Site-Safety-27/data.yaml
   ```

   The notebooks also save a crop cache here (`crops_v27_*.npy`, about 0.9 GB, not committed).
3. **Another location.** Set `LOCAL_DATASET_DIR` to any folder that contains `data.yaml`.
4. **Roboflow API key.** Set the `ROBOFLOW_API_KEY` environment variable (or a Colab secret with the same name) and the notebooks download the export.

## Expected layout

```
data/Construction-Site-Safety-27/
├── data.yaml
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```

## Facts used in the notebook

| Item | Value |
|---|---|
| Exported images | 2,799 (2,603 train / 114 valid / 82 test; Roboflow's page lists 2,801), augmented export of a 717-image source project |
| Annotation format | YOLO boxes: `class_id cx cy width height` (normalized) |
| Source classes | 10: Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle |
| Classes used | 4: Hardhat, NO-Hardhat, Safety Vest, NO-Safety Vest |
| Crops after cleaning | 11,415 train / 255 valid / 269 test |
