# Brain tumor segmentation on BraTS 2020

Outlining brain tumors in MRI scans with a 2D U-Net, a 3D U-Net and a mix of the two.
Everything here was trained on a single NVIDIA Jetson Orin (about 7.4 GB of memory shared between CPU and GPU).

![Test patient 1: expert outline, 2D model and final model](docs/images/test_patient_001.png)

The model draws three regions, the standard ones in BraTS:

- **whole tumor**: everything abnormal, including the swelling (edema) around the tumor
- **tumor core**: the tumor without the edema
- **enhancing tumor**: the active part that lights up on the T1 scan with contrast

## Results

Dice score on 55 test patients that were never used for training or for choosing settings (1.0 = perfect overlap with the expert outline):

| Model | Whole tumor | Tumor core | Enhancing tumor | Average |
|---|---|---|---|---|
| 2D U-Net | 0.882 | 0.839 | 0.706 | 0.809 |
| 3D U-Net | 0.885 | 0.812 | 0.719 | 0.805 |
| **2D + 3D mix** | **0.890** | **0.854** | 0.713 | **0.819** |

The mix averages the tumor probabilities of the two models: 60% 2D (also averaged over flipped copies of the scan) and 40% 3D.

Low-grade tumors are the weak spot, especially the enhancing part, which these tumors often barely have.
More detail is in [REPORT.md](REPORT.md).

## Data

[BraTS 2020 training data on Kaggle](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data) (369 patients, 4 MRI scans each: FLAIR, T1, T1 with contrast, T2).
The data is not in this repo. Download the zip to `data/brats2020.zip` and unzip it into `data/raw/`.

Patients are split 259 / 55 / 55 into training, validation and test, by patient, so slices of one person never end up in two sets.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On a Jetson (JetPack 6, CUDA 12.6) install the GPU build of PyTorch first:

```bash
.venv/bin/pip install --no-deps --index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple torch==2.8.0
```

## Usage

```bash
python prepare_data.py        # pack each patient into one file (data/prepared, about 9 GB)
python train.py               # 2D U-Net, about 2 h on the Jetson
python evaluate.py            # 2D test scores and pictures
python train_3d.py            # 3D U-Net, about 2 h
python ensemble.py tune       # try mixes of the two on the validation patients
python ensemble.py test       # score the final mix on the test patients
```

Training can be stopped and continued with `--resume`.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | crops each patient to 192x192 around the brain, normalises the scans and stores them as uint8 |
| `brats.py` | data loading, 2D U-Net, loss and Dice score |
| `train.py`, `evaluate.py` | 2D training and testing |
| `tune_2d.py` | checks flips and thresholds for the 2D model |
| `brats3d.py`, `train_3d.py` | 3D U-Net on 96x128x128 pieces, with extra low-grade patients |
| `ensemble.py` | mixes the 2D and 3D models |
| `brats_context.py`, `train_2d_context.py` | 2D U-Net that also sees the slices above and below (in progress) |
| `compare_options.py` | compares the possible model mixes on the validation patients |
| `results/` | training logs and score tables |

## Limitations

This is a research project, not a medical tool. The results come from one dataset and one patient split,
and the Kaggle version of the data comes as 2D slices that were normalised one slice at a time,
which limits the 3D model.

## References

If you use the data, please cite the BraTS papers:

- B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", IEEE Transactions on Medical Imaging 34(10), 2015.
- S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features", Nature Scientific Data 4:170117, 2017.
- S. Bakas et al., "Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge", arXiv:1811.02629, 2018.

The code is under the MIT license.
