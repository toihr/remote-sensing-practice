# Cloud Prediction U-Net

Extends [`Cloud Prediction`](../Cloud%20Prediction) from a single site to a map: a small U-Net gets the last four MSG cloud masks (45 minutes) and predicts the cloud mask one hour ahead for a 128 x 128 pixel window around the site.

## Setup

Run `uv sync` in the main folder. This installs everything, including the CPU version of PyTorch. Training took about 20 minutes on a desktop CPU (Ryzen 7 7700X). A GPU is used automatically if a matching PyTorch version is installed.

## Run

Download the GRIB files as described in the [main README](../README.md), then run these commands in this folder:

```bash
uv run python convert_to_zarr.py "../data/cloud-prediction/2025-05 to 06" ../data/cloud-prediction/clm_128.zarr
uv run python train.py ../data/cloud-prediction/clm_128.zarr
uv run python evaluate.py ../data/cloud-prediction/clm_128.zarr
```

- `convert_to_zarr.py` cuts out the window and stores it as a Zarr data cube with one chunk per day.
- `train.py` saves the best model to `unet.pt`. The trained model is included in this repository.
- `evaluate.py` writes `results.csv` and `example.png`.

## Method

- **Split:** chronological. Training until 5 June, validation 6 to 12 June, test 13 to 30 June 2025. No time step is used in two splits.
- **Baselines:** persistence, and logistic regression with the features of the first project on the same test samples.
- **Metrics:** accuracy and Brier score (lower is better), at the site and for the whole map.

## Results

1721 test samples, 13 to 30 June 2025, 1 hour lead time:

| Area | Model | Accuracy | Brier score |
|---|---|---|---|
| Site | Persistence | 0.863 | 0.137 |
| Site | Logistic regression | 0.904 | 0.075 |
| Site | **U-Net** | **0.911** | **0.066** |
| Whole map | Persistence | 0.845 | 0.155 |
| Whole map | **U-Net** | **0.880** | **0.087** |

![Example forecasts](example.png)

Top: a test sample with a typical amount of change. Bottom: the sample with the largest change, where the model misses most of the new cloud. This happens shortly after sunrise, so part of it may come from the cloud mask itself switching from night to day detection. I have not checked this.

- The U-Net beats persistence by 4.8 percentage points at the site and by 3.5 across the whole map.
- At the site, its accuracy is only 0.7 points above logistic regression. With neighbouring time steps this similar, that is not a clear difference. The lower Brier score suggests better probabilities.
- Validation loss stopped improving after 12 epochs, so more data is more promising than longer training.

## Limitations

Two months of one season and one region. Neighbouring time steps are very similar, so the number of independent samples is much smaller than the number of files.
