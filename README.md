# MeLA-KaNet

Metric Learning Aware KAN-based Net for Efficient Hyperspectral Change Detection.

This repository contains the PyTorch implementation of CADML, SSFE and CoK-SegNet in a single script, `mela_kanet.py`. The segmentation backbone is inspired by U-KAN (Li et al., AAAI 2025).

## Installation

Install PyTorch for your hardware using the instructions at https://pytorch.org/get-started/locally/. Install the remaining dependencies:

```bash
pip install numpy scipy scikit-learn matplotlib tqdm
```

## Data

The default input is the USA multiclass dataset. Place the following MATLAB files in the same directory as the script, or pass their directory using `--data-dir`.

| File | MATLAB variable | Shape |
| --- | --- | --- |
| `Usa_T1.mat` | `T1` | H × W × B |
| `Usa_T2.mat` | `T2` | H × W × B |
| `Usa_Multiple.mat` | `Multiple` | H × W or H × W × 3 |

The two acquisitions must be co-registered. The reference map uses zero (black for RGB labels) for unchanged pixels. Other labels are mapped to consecutive class IDs. The default expects seven classes. For another dataset, edit the filenames, MATLAB variable names, unchanged label and expected class count in `CONFIG`. The loader accepts SciPy-compatible MATLAB files; MATLAB v7.3 files must be converted first. Datasets are not distributed here.

## Training

```bash
python mela_kanet.py --data-dir . --device cuda
```

To train a binary variant using the same spline architecture and collapse all nonzero labels into a single changed class:

```bash
python mela_kanet.py --data-dir . --task binary --device cuda --output-dir outputs_binary
```

This binary option is derived from the supplied multiclass code; it is not a separate reproduction of a binary-specific architecture.

For an installation check on a real input scene, reduce the run and epoch counts:

```bash
python mela_kanet.py --data-dir . --runs 1 --cadml-epochs 1 --seg-epochs 1 --no-tsne --output-dir outputs_check
```

Use `python mela_kanet.py --help` for command-line options. Output directories must not already exist, to prevent accidental overwriting of runs.

## Configuration

| Setting | Value |
| --- | --- |
| Patch size / stride | 32 / 32 |
| Train / validation / test | 20 / 10 / 70% |
| CADML / segmentation epochs | 500 / 500 |
| Optimizer | AdamW |
| Learning rates | 2e-4 / 1e-4 |
| Weight decay | 1e-5 / 1e-4 |
| Batch sizes | 64 / 4 |
| Segmentation gradient accumulation | 2 |
| CADML margin | 1.0 |
| CADML coefficients | 1, 1e-4, 1, 1e-7 |
| Change-ratio threshold | 0.30 |
| Mining | Upper and lower 30% distance quantiles |
| Segmentation loss | 0.5 WCE + 0.5 Tversky |
| Tversky alpha / beta | 0.7 / 0.3 |
| Runs | 10 |
| Seeds | 123 + 100 × run index (zero-based) |

The Siamese trunk is frozen during segmentation, including Batch Normalization buffers. SSFE and CoK-SegNet remain trainable. No auxiliary structural loss is used. Stage-II validation is monitored every epoch, with fixed-duration training and final-epoch parameters.

## Evaluation protocol

The default `heldout_patch` protocol splits complete, non-overlapping original patches before fitting normalization, CADML training, mining or augmentation. Split sizes are rounded down for train and validation, with the remaining patches assigned to testing. Boundary patches are excluded from this split, but included in full-scene maps. Augmentation is restricted to training. The primary metrics use held-out test patches; full-scene scores are also recorded separately. There is no spatial buffer between adjacent patches. This is not a random labeled-pixel or contiguous buffered-region split.

The earlier scene-level procedure can be selected with `--protocol legacy_scene --output-dir outputs_scene`. It normalizes and pretrains CADML on the entire scene and splits the augmented patch collection. Validation/test samples can share original patches with training, use online augmentation, and are monitored each epoch. Primary metrics are full-scene metrics including training areas, not independent test performance.

Precision, recall and F1 use macro averaging over labels present in the reference or prediction. Mean IoU and Dice include all configured classes. OA and Kappa are computed globally. Per-class scores and binary changed-class scores are available in the metrics JSON. Across-run standard deviations use the population convention (ddof=0). CUDA determinism is not enforced.

## Outputs

Each run saves a checkpoint (`final.pt`), configuration and split information, metrics, predicted label map, evaluation mask, confusion matrix, training curves and optional t-SNE plots. The experiment directory also contains `per_run_results.csv`, `summary.json`, `multirun_summary.txt` and multi-run plots.

## Reproducibility

The single-file version retains the model and training procedures of the revised modular release. The default settings differ from the initially supplied experimental script. The revised code has been checked with synthetic inputs, but full benchmark scores have not been reproduced here. No pretrained weights or benchmark results are distributed.

## Citation

If you use this implementation, please cite the accompanying MeLA-KaNet manuscript and acknowledge U-KAN where appropriate.
