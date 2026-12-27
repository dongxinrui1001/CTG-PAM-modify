# README

## Project Overview

This repository contains an adapted copy of the CTG-PAM code for the paper "Wu, R., Chen, Z., Yu, J. et al. A graph-learning based model for automatic diagnosis of Sjögren’s syndrome on digital pathological images: a multicentre cohort study. J Transl Med 22, 748 (2024). https://doi.org/10.1186/s12967-024-05550-8".

## Directory Structure

See the [code and architecture walkthrough (中文)](PROJECT_ARCHITECTURE.md) for the feature extraction, graph construction, training, and WSI adaptation workflow.

```
├── cell_tissue_graph.py
├── classification.py
├── detector.py
├── utils.py
├── model.py
└── scripts/
```

## Main Components

### Code

- **cell_tissue_graph.py**: Main code for CTG-PAM. This script is used to perform the diagnosis of SS by CTG-PAM, executing different steps based on the parameter settings: `pre`, `single`, `ctg`, `detect`, and `all`. The `all` parameter executes all steps in sequence, from preprocessing (detection of cells and tissue structures) to the final diagnosis of SS. For example, to perform lymphocyte recognition and SS diagnosis, use the following command:
  ```bash
  python cell_tissue_graph.py detect --dataset path/to/prepared_rois
  ```

- **classification.py**: Used for training and testing the neural network for cell classification in CTG-PAM. An example of a training command:
  ```bash
  python classification.py train 50 50 50 0.001 0 20 2 50 5 ctg --dataset path/to/labeled_training_rois
  ```
  Here, the parameters after `train` specify the network width, batch size, number of epochs, learning rate, GPU index, and feature evolution hyperparameters. The last parameter, `ctg`, indicates the use of CTG features. Changing `ctg` to `ccg` uses only CCG features. An example of a testing command:
  ```bash
  python classification.py test 50 0 20 2 50 5 ctg --dataset path/to/labeled_test_rois
  ```
  The parameters after `test` specify the network width, GPU index, and other feature evolution hyperparameters.

- Other scripts (`detector.py`, `utils.py`, `model.py`) are auxiliary and not intended for direct execution.

### Running on your data

For CTG-PAM, pass a directory of ROI subfolders with `--dataset`. Each subfolder
contains `img.png`. Optional `gla_mask.png` and `lym_mask.png` provide gland-cell
and lymphocyte labels for evaluation or training. The `detect` stage expects the
intermediate features already on disk. Training and testing require prepared
features and cell labels in the respective `--dataset` directory.

To segment only nuclei from a QuPath tile export, point the StarDist script at
the folder containing `tiles.csv` and its tile subfolders:

```bash
python -m scripts.segment_nuclei path/to/qupath_export path/to/nuclei_output
```

This saves one `cell_map.npy` per tile and a `nucleus_counts.csv` with tile
coordinates and raw detection counts.

To classify those nuclei with the pretrained CCG model, place `ccg.pth` in
your local `models/` directory and run:

```bash
python -m scripts.classify_ccg path/to/qupath_export path/to/nuclei_output path/to/new_ccg_output
```

This reads the existing StarDist masks without running SAM. It writes
`tile_cells.csv` with per-tile predictions, `cells_deduplicated.csv` with Level 0
coordinates after overlap matching, and `summary.json` with counts. Tiles with no
nuclei are skipped. For tiles with fewer than 20 nuclei, the CCG uses the available
neighbors and keeps a review flag on affected detections that survive overlap
matching.

For full CTG-PAM, provide both `models/ctg_pam.pth` and the SAM ViT-H
checkpoint. The CTG command reuses the StarDist masks and runs SAM only on
tiles with detections:

```bash
python -m scripts.classify_ctg path/to/qupath_export path/to/nuclei_output path/to/new_ctg_output --sam-checkpoint models/sam_vit_h_4b8939.pth
```

The CSV files include each nucleus's number of cell-to-tissue edges. A tile
with no retained SAM regions uses the isolated-node CTG feature and is flagged
for review. If a run is interrupted, repeat the same command with `--resume` to
reuse its saved SAM masks.

### Models

The model checkpoints are distributed separately. If you have access to the
[original CTG-PAM repository](https://github.com/Pan-Wu/CTG-PAM) weights,
place `ctg_pam.pth` and `ccg.pth` in a local `models/` directory. To run the
SAM preprocessing stage, separately download the ViT-H checkpoint from the
[SAM project](https://github.com/facebookresearch/segment-anything#model-checkpoints)
and pass its local path via `--sam-checkpoint`.

## Libraries requirements

```
scikit-image==0.24.0
torch==2.3.1+cu118
segment-anything==1.0
stardist==0.9.1
tensorflow==2.13.1
networkx==3.0
```
