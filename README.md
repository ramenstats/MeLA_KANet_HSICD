# MeLA-KaNet

**Metric Learning Aware KAN-based Net for Efficient Hyperspectral Change Detection**

Ramen Ghosh and Samiran Das

PyTorch implementation of MeLA-KaNet for bi-temporal hyperspectral image change detection. The network combines class-aware disentangled metric learning (CADML), a spatio-spectral feature extractor (SSFE), and a convolutional KAN-based segmentation network (CoK-SegNet).

## Method

The model is trained in two stages.

1. CADML is trained on paired HSI patches using binary patch-level change supervision. All nonzero transition labels are grouped into the changed category. A patch is positive if at least 30% of its pixels are changed.
2. The pretrained Siamese trunk is frozen. The absolute temporal feature difference and the two temporal feature maps are concatenated with SSFE features. CoK-SegNet uses this hybrid representation to predict a dense change map. The original transition labels are retained for multiclass segmentation.

CoK-SegNet uses a U-shaped encoder–decoder with B-spline KAN transformations and depthwise convolution at each resolution. The design is inspired by [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN).

## Installation

Python 3.10 or later is recommended. Install a PyTorch build appropriate for the hardware using the instructions at [pytorch.org](https://pytorch.org/get-started/locally/). CUDA is recommended for training; CPU execution is supported for small tests.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate PyTorch build first; for example, a CPU build:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\Activate.ps1`. Run the following commands from the repository root.

## Data preparation

The original script loads the USA multiclass dataset in MATLAB format. Place the files as follows:

```text
data/
└── USA/
    ├── Usa_T1.mat         # variable: T1
    ├── Usa_T2.mat         # variable: T2
    └── Usa_Multiple.mat   # variable: Multiple
```

The two cubes must have matching shapes `(height, width, bands)`. The reference map must have shape `(height, width)` or `(height, width, 3)` for RGB labels. The USA configuration assumes that black (RGB 0,0,0) or integer 0 denotes unchanged pixels, and expects seven classes. RGB colors are mapped to integer class IDs. The mapping used in each run is saved in `label_mapping.json`.

Data are not distributed with this repository. Obtain the data from the original dataset providers and check the corresponding terms of use. See [data/README.md](data/README.md) for the MATLAB keys and configuring other datasets.

## Training

### Multiclass CD (default)

```bash
python -m mela_kanet.train --config configs/usa_heldout.json
```

The default configuration uses a 20:10:70 train/validation/test split of complete original 32×32 patches. Splitting precedes normalization fitting, CADML training, patch mining and augmentation. Validation and test patches are not augmented. Test metrics are computed after training; full-scene reconstruction is saved separately. These are randomly assigned non-overlapping patches, not contiguous regions with a spatial exclusion buffer.

### Binary CD

```bash
python -m mela_kanet.train --config configs/usa_binary_spline.json
```

This option collapses nonzero transition labels into a single changed class and uses the same B-spline backbone and held-out patch protocol. It reports macro metrics across both classes and exports changed-class scores separately. It is derived from the supplied multiclass model, not a verified reproduction of a separately trained binary architecture.

### Scene-level evaluation (optional)

```bash
python -m mela_kanet.train --config configs/usa_legacy.json
```

For comparison with the earlier scene-level workflow, this option trains CADML on the full scene and partitions augmented samples in a 20:10:70 ratio. It uses the updated loss and training schedule. Since augmented samples can share source patches across subsets, its full-scene scores are reconstruction scores, not independent test results. Use the default held-out protocol for independent patch evaluation.

### Single run / custom output

```bash
python -m mela_kanet.train --config configs/usa_heldout.json \
    --data-dir /path/to/USA --output-dir outputs/usa_run1 \
    --runs 1 --device cuda
```

For a shorter debugging run, add `--cadml-epochs 2 --seg-epochs 2 --no-tsne`. Use a new output directory for each experiment. Edit the JSON configuration to change split fractions, loss weights, Tversky coefficients or augmentation settings. The resolved configuration is saved with the outputs.

## Training settings

The benchmark configurations use the following training settings requested for the manuscript revision. The synthetic smoke configuration uses one epoch per stage and one run.

| Setting | Value |
| --- | --- |
| Patch size / stride | 32 / 32 |
| CADML latent dimension | 128 |
| CADML contrastive margin | 1.0 |
| CADML loss coefficients | 1, 1e-4, 1, 1e-7 |
| CADML optimizer / learning rate | AdamW / 2e-4 |
| CADML epochs / batch size | 500 / 64 |
| Segmentation optimizer / learning rate | AdamW / 1e-4 |
| Segmentation epochs / batch size | 500 / 4 |
| Gradient accumulation | 2 iterations |
| WCE / Tversky loss weights | 0.5 / 0.5 |
| Tversky FP / FN coefficients | 0.7 / 0.3 |
| Tversky smoothing | 1e-6 |
| Train / validation / test | 20% / 10% / 70% |
| Stage I / II weight decay | 1e-5 / 1e-4 |
| B-spline grid size / degree | 5 / 3 (8 basis coefficients) |
| Independent runs | 10 |
| Run seeds | 123, 223, …, 1023 |
| Early stopping | None; final-epoch parameters |

Stage II minimizes $\mathcal{L}_{\mathrm{seg}}=0.5\mathcal{L}_{\mathrm{wce}}+0.5\mathcal{L}_{\mathrm{tv}}$. No auxiliary structural loss is used. SSFE remains trainable through the segmentation objective, while the CADML trunk and its Batch Normalization buffers remain frozen. The Tversky coefficients penalize false positives more strongly than false negatives.

See [docs/protocols.md](docs/protocols.md) for details on normalization, class weighting, augmentation, metrics and changes relative to the original script.

## Outputs

Each run produces:

- `final.pt`: CADML, frozen trunk, SSFE and CoK-SegNet state dictionaries and the configuration.
- `prediction.npy`, `prediction.png`, `prediction_overview.png`: reconstructed change map and visualization.
- `evaluation_mask.npy`: pixels included in the primary evaluation.
- `metrics.json`: overall and per-class scores, confusion matrices, weights and parameter counts.
- `split.json`, `label_mapping.json`: split indices, original patch coordinates and class mapping.
- `history.json`, `segmentation_curves.png`, `ddml_tsne.png` (when enabled): training diagnostics.

Across runs, `per_run_results.csv`, `summary.json`, `multirun_summary.txt`, and boxplots summarize performance. Precision, recall and F1 are macro-averaged over the classes present in the evaluated reference or prediction; mIoU averages all configured classes. The standard deviation uses `ddof=0`. Metrics in the JSON/CSV are fractions, not percentages.

## Quick check

The following creates an artificial scene and runs one epoch per stage. This is only an installation check, not a benchmark experiment.

```bash
python scripts/make_smoke_data.py
python -m mela_kanet.train --config configs/smoke.json --device cpu --threads 1
python -m pip install pytest
python -m pytest -q
```

## Repository structure

```text
mela_kanet/
    models.py         # CADML, SSFE, ConvKAN and CoK-SegNet
    losses.py         # Metric learning, weighted CE and Tversky
    data.py           # MATLAB loading, normalization, patches and splits
    augmentation.py   # Offline and online transforms
    metrics.py        # Pixel-level metrics
    visualize.py      # Change maps, confusion matrices and t-SNE
    train.py          # Two-stage training and multi-run evaluation
configs/              # USA and smoke-test configurations
scripts/              # Synthetic installation check
tests/                # Core implementation tests
data/                 # Dataset layout instructions
docs/                 # Protocol and release notes
```

## Reproducibility

The current release updates the supplied multiclass implementation to the settings above. Benchmark data and original run manifests were not provided, so the revised configuration has not been verified against the numerical results in the manuscript. The original scene-level script used a different schedule, split and loss. A fresh benchmark run is required to establish scores for this revision. See [docs/validation.md](docs/validation.md) for the checks completed and [docs/protocols.md](docs/protocols.md) for protocol details.

## Citation

If this implementation is useful in your research, please cite the accompanying manuscript:

```bibtex
@unpublished{ghosh_melakanet,
  author = {Ghosh, Ramen and Das, Samiran},
  title  = {{MeLA-KaNet}: Metric Learning Aware {KAN}-based Net for Efficient Hyperspectral Change Detection},
  note   = {Manuscript}
}
```

Publication details should be updated once the final bibliographic record is available.

## Acknowledgments

The segmentation design builds on the KAN formulation and the U-KAN architecture:

- Liu et al., *KAN: Kolmogorov-Arnold Networks*, [arXiv:2404.19756](https://arxiv.org/abs/2404.19756).
- Li et al., *U-KAN Makes Strong Backbone for Medical Image Segmentation and Generation*, AAAI 2025, pp. 4652–4660. [Project page](https://yes-u-kan.github.io/).

## License

A distribution license has not yet been specified. Contact the authors before redistributing or reusing the code. Dataset licenses are separate from the software.
