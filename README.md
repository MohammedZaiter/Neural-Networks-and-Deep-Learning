# SafeSight — PPE Compliance Classification with Deep Learning

SafeSight classifies cropped regions from construction-site images into 4 PPE classes: `Hardhat`, `NO-Hardhat`, `Safety Vest` and `NO-Safety Vest`. It compares models of increasing capacity: an MLP baseline, CNNs trained from scratch, controlled one-change-at-a-time experiments, a grid search and a combined best CNN, and transfer learning with MobileNetV2 (frozen, partial and full fine-tuning, on 10% and 100% of the data).

> **Scope:** this is a **crop / region classifier**. It relies on the dataset's annotated bounding boxes. It does not do full-scene detection or associate people with their gear, so mAP is not the main metric here.

## Repository layout

```
├── Checkpoints/                   best checkpoint of every experiment (.keras) + final_ppe_classifier.keras
├── Delivery/                      Project_Info.txt + make_zip.py (builds the submission zip 9663_9644.zip)
├── Notebooks/
│   ├── 1_SafeSight_CNN_From_Scratch.ipynb               sections 1-4: data, MLP → CNNs, tuning, best CNN + its test
│   └── 2_SafeSight_Transfer_Learning_Fine_Tuning.ipynb  sections 5-8: MobileNetV2 frozen / fine-tuned, final test, demo
├── Presentation/                  slides (PPTX)
├── Report/                        project report (DOCX)
├── data/                          dataset location (not committed, see data/README.md)
├── results/                       CSV / JSON results of every experiment
│   └── figures/                   plots
├── requirements.txt
└── README.md
```

## Notebook structure

The project is split into two self-contained notebooks: there is no separate Python module, so a notebook and the dataset zip are all that is needed. The Settings cell holds the imports, paths and constants; every other function (data pipeline, models, training loop, metrics, plots) is defined at the top of the cell where it is first used, followed by the code of that step. Every code cell has an explanation, and each stage ends with its observations.

| Notebook | Sections |
|---|---|
| **1. CNN from scratch** | 0 Colab setup · 1 Dataset selection · 2 Data preprocessing (annotation audit, outlier rule, exploration, leakage check, normalization, augmentation, class weights) · 3 Step-by-step models (MLP → CNN (ReLU) → CNN (ELU + dropout + L2)) · 4 Hyperparameter tuning (one change at a time with a 3-seed noise floor, grid search over learning rate x batch size, combined best CNN) · 7 Evaluation of the models from scratch (held-out test of the best CNN) |
| **2. Transfer learning / fine-tuning** | 0 Colab setup · 1-2 Dataset and preprocessing (same pipeline) · 5 Transfer learning (MobileNetV2 frozen, fine-tune last 30 layers, fine-tune all layers; convergence, 10% vs 100% of the data, cost) · 6 Integration of course topics · 7 Evaluation (model comparison, held-out test, learning curves, error analysis, challenges) · 8 Conclusion · Appendix: demo (load a checkpoint and test it) |

Notebook 2 does not need notebook 1: if `results/best_cnn_config.json` is missing it uses the best-CNN settings found in our run.

## Results

Validation set (model selection by macro-F1):

| Model | Accuracy | Macro-F1 | Balanced acc. | Unsafe recall |
|-------|---------:|---------:|--------------:|--------------:|
| 01 MLP baseline | 0.573 | 0.568 | 0.592 | 0.574 |
| 02 CNN (ReLU) | 0.702 | 0.696 | 0.710 | 0.778 |
| 03 CNN (ELU + dropout) | 0.694 | 0.689 | 0.709 | 0.692 |
| 07 Best CNN (4 blocks, Flatten head, no dropout, 30 epochs) | 0.886 | 0.882 | 0.888 | 0.884 |
| 05 Transfer learning (frozen) | 0.855 | 0.849 | 0.859 | 0.846 |
| **06 Transfer learning (fine-tune last 30 layers)** | **0.898** | **0.896** | **0.900** | **0.907** |
| 08 Transfer learning (fine-tune all layers) | 0.878 | 0.870 | 0.871 | 0.875 |

Held-out test set, chosen model `06_transfer_finetuned` (269 crops):

| Accuracy | Macro-F1 | Balanced acc. | Unsafe recall |
|---------:|---------:|--------------:|--------------:|
| 0.914 | 0.909 | 0.920 | 0.924 |

The test set was not used for tuning.

**Controlled experiments (section 4).** The baseline CNN trained with 3 seeds gives 0.666–0.751 macro-F1 (mean 0.714); a change counts only outside that range. 4 of 27 changes beat it: 4 conv blocks (+0.118), Flatten instead of global average pooling (+0.087), 30 epochs without early stopping (+0.052) and no dropout (+0.040). 5 are worse, the largest being Adam with lr 0.01 (−0.171) and 2 conv blocks (−0.157). Combined, they give `07_cnn_best` (0.882). Details: `results/ablation_results.csv`, `results/best_cnn_config.json`.

**Transfer comparison (section 5)**, 10 epochs per setup, validation macro-F1:

| Setup | 10% of the data | 100% of the data |
|---|---:|---:|
| CNN from scratch (best recipe) | 0.485 | 0.819 |
| MobileNetV2 frozen | 0.745 | 0.826 |
| Fine-tune last 30 layers | 0.797 | **0.868** |
| Fine-tune all layers | 0.808 | 0.814 |

## Where the data, weights and models come from

| Item | Source | Where it ends up |
|---|---|---|
| **Dataset** | Downloaded from Roboflow Universe with the `roboflow` Python package (YOLOv8 export, about 150 MB). Needs a Roboflow private API key in a `ROBOFLOW_API_KEY` Colab secret or environment variable. | `data/Construction-Site-Safety-27/` (gitignored); `/content/data/` on Colab |
| **Pretrained weights** | ImageNet weights for MobileNetV2 (`mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_160_no_top.h5`, 9.4 MB), downloaded automatically by `keras.applications` on first use | Keras cache: `~/.keras/models/` |
| **Trained models** | Trained by the notebook; nothing else is downloaded | `Checkpoints/<name>.keras` (best epoch of each experiment), `Checkpoints/final_ppe_classifier.keras` (chosen model) |
| **Results** | Written by the notebook | `results/`, `results/figures/` |

### Training environment

Experiments 01–06 come from **a first run on a local machine** (Windows, CPU only, Python 3.12.10, TensorFlow / Keras 2.19.1). The experiments added later (`07_*`, `08_*`, `abl_*`, `tl_*`) are trained on a Google Colab T4 GPU; the `device` column of `results/experiment_benchmark.csv` records which hardware trained each one.

| Stage | Experiments | Training time (CPU) |
|---|---|---:|
| Step-by-step models | 01 MLP, 02 CNN (ReLU), 03 CNN (ELU) | 2.1 h |
| Transfer learning | 05 frozen, 06 fine-tuned | 0.8 h |

| Stage (Colab T4) | Experiments | Training time (GPU) |
|---|---|---:|
| Controlled experiments and grid search | `abl_*`, `grid_*` | 2.1 h |
| Combined best CNN and full fine-tuning | `07_cnn_best`, `08_transfer_finetune_all` | 0.25 h |
| Transfer comparison (10% and 100%) | `tl_*` | 0.2 h |

The first run also included a 6-trial random search (3.8 h), later replaced by the controlled experiments of section 4.

### Running in Google Colab (recommended for training)

1. Download the dataset in **YOLOv8** format from the [dataset page](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27) (*Download Dataset → YOLOv8 → Download zip to computer*).
2. Open a notebook in [Google Colab](https://colab.research.google.com/) (*File → Upload notebook*) and choose **Runtime → Change runtime type → T4 GPU**.
3. Put the zip in the Colab *Files* panel or in the top folder of Google Drive (otherwise the dataset cell opens an upload dialog). A Colab secret `ROBOFLOW_API_KEY` with a Roboflow private API key also works.
4. **Runtime → Run all.** With `USE_DRIVE = True` (default) Google Drive is mounted and checkpoints and results are saved in `My Drive/SafeSight/`; the dataset and the crop cache stay on the local Colab disk (`/content/data`).
5. If a session disconnects, run all again: with `RETRAIN = False`, experiments that already have a checkpoint are loaded and only the missing ones are trained. Training time on a T4: about 2.5 h for notebook 1, 30 min for notebook 2.
6. To bring the results back, copy `Checkpoints/` and `results/` from `My Drive/SafeSight/` into the local repository.

## Dataset

[Construction Site Safety v27](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27) (YOLOv8 export, 2,799 augmented images, 10 classes), by Roboflow Universe Projects, licensed **CC BY 4.0**.

The dataset is **not committed** to this repository. See [data/README.md](data/README.md) for how to obtain it.

## Reproducing locally

1. Install the dependencies (Python 3.12; TensorFlow 2.16–2.19 does not install on Python 3.13 or newer):

   ```powershell
   py -V:3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt ipykernel
   ```

   Then select the `.venv` kernel in VS Code / Jupyter.
2. Provide the dataset in one of three ways:
   - Put the YOLOv8 zip in `data/` (or set `DATASET_ZIP` to its path); the notebook extracts it.
   - Extract a YOLOv8 export to `data/Construction-Site-Safety-27/`.
   - Set `LOCAL_DATASET_DIR` to any extracted YOLOv8 export.
   - Set the `ROBOFLOW_API_KEY` environment variable; the notebook downloads into `data/`.
3. Run the notebooks from the `Notebooks/` folder (checkpoints and results then go to the repository's `Checkpoints/` and `results/`). By default (`RETRAIN = False`) every experiment with a checkpoint in `Checkpoints/` is **loaded** instead of trained, and only the missing ones are trained. Set `RETRAIN = True` to train everything from scratch (use a GPU).

Never commit API keys or put them in notebooks, slides, or screenshots.

Key configuration (`results/configuration.json`): image size 160, batch size 32, 15 scratch epochs, 15 transfer epochs, 8 fine-tune epochs, 15 epochs per controlled experiment (30 without early stopping for the number-of-epochs run), 30 for the combined CNN and 10 per setup in the transfer comparison.

Result files written by the notebook (`results/`): `validation_results.csv` (every experiment), `experiment_benchmark.csv` (parameters, receptive field, latency, epochs, seconds per epoch, train–validation gap), `ablation_results.csv`, `best_cnn_config.json`, `transfer_comparison.csv`, `main_models_benchmark.csv`, `training_histories.json`, `final_metrics.json`, `classification_report.json`, `crop_manifest.csv`.

## References

Dataset: Roboflow Universe Projects, *Construction Site Safety* v27 (CC BY 4.0). Pre-trained model: MobileNetV2 (Sandler et al., 2018), ImageNet weights from `keras.applications`. The full reference list is at the end of notebook 2 (section 8).
