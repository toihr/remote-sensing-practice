# Cloud Prediction U-Net

Extends [`Cloud Prediction`](../Cloud%20Prediction) from a single site to a map: a small U-Net gets the last four MSG cloud masks (45 minutes) and predicts the cloud mask one hour ahead for a 128 x 128 pixel window around the site.

## 1. Convert the GRIB files to Zarr

**Raw data on the NAS:** adjust the data path in `docker-compose.yml`, run the container there and copy the resulting `clm_128.zarr` folder to `data/` in this folder.

```bash
docker compose run --rm convert
```

**Raw data available in WSL or Linux:** no container needed, `pygrib` installs directly (see step 2).

```bash
pip install pygrib
python convert_to_zarr.py "../data/cloud-prediction/2025-05 to 06" data/clm_128.zarr
```

## 2. Install (WSL2 with Ubuntu 24.04, Python 3.12, AMD GPU)

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
```

Install the Radeon software and then PyTorch into this environment with the [AMD instructions for WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html), then:

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Without a GPU everything also runs on the CPU, only slower.

## 3. Train and evaluate

```bash
python train.py data/clm_128.zarr
python evaluate.py data/clm_128.zarr
```

`evaluate.py` writes `results.csv` and `example.png`.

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

![Example forecast](example.png)

- The U-Net beats persistence by 4.8 percentage points at the site and by 3.5 across the whole map.
- At the site, its accuracy is only 0.7 points above logistic regression. With neighbouring time steps this similar, that is not a clear difference. The lower Brier score suggests better probabilities.
- Validation loss stopped improving after 12 epochs, so more data is more promising than longer training.
## Limitations

Two months of one season and one region. Neighbouring time steps are very similar, so the number of independent samples is much smaller than the number of files.
