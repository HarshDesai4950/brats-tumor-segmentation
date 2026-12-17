# Project report

## Goal

Outline brain tumors in MRI (whole tumor, tumor core, enhancing tumor) on the BraTS 2020 data,
using only a Jetson Orin for training.

## Data preparation

- 369 patients, 155 slices each (57,195 slices). Each slice has 4 scans (FLAIR, T1, T1 with contrast, T2) and 3 label channels.
- Slices with almost no brain were dropped, which leaves 49,750 slices, 24,422 of them with tumor.
- Each patient is cropped to 192x192 around the brain. This lost 18 of 36.7 million tumor pixels.
- The scans in this version of the dataset are already normalised per slice, so I normalised them again over the brain pixels only and stored them as uint8 to save memory.
- I checked which channel is which from the data itself: enhancing tumor is brightest in channel 2 (T1 with contrast) and edema in channel 0 (FLAIR).
- Split by patient: 259 training, 55 validation, 55 test (seed 42).

## Models

| | 2D U-Net | 3D U-Net |
|---|---|---|
| Input | one slice, 4 channels | 96x128x128 piece, 4 channels |
| Size | 7.8M parameters (width 32, 5 levels) | 5.6M parameters (width 16, 5 levels) |
| Training | 20 rounds of 20,408 slices, batch 12 | 30 rounds of 500 pieces, batch 1 |
| Time on the Jetson | about 2 h | about 2 h |
| Best round | 10 | 28 |

Both use BCE plus Dice loss, AdamW with a one-cycle learning rate, mixed precision and random flips plus brightness/contrast changes.
The 3D model drew low-grade patients twice as often, because the 2D model was weakest on them.
Batch 2 for the 3D model did not fit in memory, so it uses batch 1.

## Validation results

| | Whole tumor | Tumor core | Enhancing tumor | Average |
|---|---|---|---|---|
| 2D U-Net | 0.898 | 0.864 | 0.782 | 0.848 |
| 2D U-Net with flips | 0.900 | 0.867 | 0.785 | 0.851 |
| 3D U-Net | 0.897 | 0.857 | 0.773 | 0.843 |
| 60% 2D + 40% 3D | 0.905 | 0.874 | 0.793 | 0.857 |

The 2D scores stopped improving after round 10. The 3D scores flattened out in the last rounds.

## What I looked at after the 2D model

Seven of the eight worst validation patients had low-grade tumors:

| Grade (validation) | Whole tumor | Tumor core | Enhancing tumor |
|---|---|---|---|
| High-grade (42) | 0.90 | 0.92 | 0.87 |
| Low-grade (13) | 0.91 | 0.67 | 0.50 |

The model finds these tumors fine but mixes up the core and the edema, and it misses or invents small enhancing areas.

![Worst validation patients for the 2D model](docs/images/worst_validation_2d.png)

Things I tried and dropped:

- **Removing small enhancing spots**: made the enhancing score worse.
- **A different mix and threshold for each region**: looked better on the validation patients (0.859) but only reached 0.851 in a cross-check (choose on 4/5 of the patients, score on the other 1/5), so it was overfitting.
- **Flips for the 3D model**: no gain, four times slower.

The single 60/40 mix was picked in 201 of 250 cross-check runs and beat the 2D model alone for 43 of 55 validation patients.

## Test results

Scored once, after all choices were made on the validation patients.

| | Whole tumor | Tumor core | Enhancing tumor | Average |
|---|---|---|---|---|
| 2D U-Net (flips) | 0.882 | 0.839 | 0.706 | 0.809 |
| 3D U-Net | 0.885 | 0.812 | 0.719 | 0.805 |
| **60% 2D + 40% 3D** | **0.890** | **0.854** | 0.713 | **0.819** |

Low-grade test patients (14):

| | Tumor core | Enhancing tumor |
|---|---|---|
| 2D U-Net | 0.699 | 0.313 |
| 3D U-Net | 0.748 | 0.439 |
| 60% 2D + 40% 3D | 0.744 | 0.336 |

Seven test patients still score 0 for enhancing tumor, mostly cases where the model and the expert disagree on whether there is any.

![Test patient 47](docs/images/test_patient_047.png)

## Next

- A 2D model that also sees the slice above and below, trained with more low-grade patients (in progress).
- nnU-Net on a bigger GPU, with the original BraTS NIfTI files.
