"""Data loading and model, shared by train.py and evaluate.py."""
import numpy as np
import torch
import torch.nn as nn
import xarray as xr

N_IN = 4                    # input frames: t-45, t-30, t-15 min and t
LEAD = 4                    # forecast 4 steps = 1 hour ahead
SITE = 64                   # the site is pixel [64, 64]
STEP = np.timedelta64(15, "m")

# Chronological split without overlap (end dates are exclusive)
SPLITS = {
    "train": ("2025-05-01", "2025-06-06"),
    "val": ("2025-06-06", "2025-06-13"),
    "test": ("2025-06-13", "2025-07-01"),
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # AMD is "cuda" too


def load_data(path):
    """Return the times and the binary cloud maps (1 = cloudy) on the GPU."""
    clm = xr.open_zarr(path)["clm"].load()
    cloudy = torch.from_numpy((clm.values == 2).astype(np.uint8)).to(DEVICE)
    return clm.time.values, cloudy


def sample_index(times, split):
    """Positions t whose inputs and target lie in the split, without a time gap."""
    start, end = (np.datetime64(d) for d in SPLITS[split])
    t = np.arange(N_IN - 1, len(times) - LEAD)
    first, last = times[t - N_IN + 1], times[t + LEAD]
    ok = (last - first == (N_IN - 1 + LEAD) * STEP) & (first >= start) & (last < end)
    return torch.from_numpy(t[ok]).to(DEVICE)


def make_batch(cloudy, t):
    offsets = torch.arange(-N_IN + 1, 1, device=t.device)
    x = cloudy[t[:, None] + offsets].float()    # (batch, N_IN, y, x)
    y = cloudy[t + LEAD].float()[:, None]       # (batch, 1, y, x)
    return x, y


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, width=16, dropout=0.2):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList([block(N_IN, w[0]), block(w[0], w[1]), block(w[1], w[2])])
        self.middle = nn.Sequential(block(w[2], w[3]), nn.Dropout2d(dropout))
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in (2, 1, 0)])
        self.merge = nn.ModuleList([block(w[i] * 2, w[i]) for i in (2, 1, 0)])
        self.head = nn.Conv2d(w[0], 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)
        x = self.middle(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            x = merge(torch.cat([up(x), skip], dim=1))
        return self.head(x)     # logits, use sigmoid for probabilities


@torch.no_grad()
def predict(model, cloudy, index, batch_size=64):
    """Cloud probability maps and the true maps for all samples in index."""
    model.eval()
    probs, truth = [], []
    for t in index.split(batch_size):
        x, y = make_batch(cloudy, t)
        probs.append(torch.sigmoid(model(x))[:, 0].cpu())
        truth.append(y[:, 0].cpu())
    return torch.cat(probs).numpy(), torch.cat(truth).numpy()
