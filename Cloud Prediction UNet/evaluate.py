"""Compare persistence, logistic regression and U-Net on the same test samples.

Usage: python evaluate.py data/clm_128.zarr
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DEVICE, LEAD, SITE, UNet, load_data, predict, sample_index

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--model", default="unet.pt")
args = parser.parse_args()


def features(maps, times, t):
    """The features of "analyze data.ipynb": lags, rings, sectors, trends, time of day."""
    m = maps[:, SITE - 20:SITE + 21, SITE - 20:SITE + 21].astype(np.float32)
    total = {r: m[:, 20 - r:21 + r, 20 - r:21 + r].sum((1, 2)) for r in (0, 2, 5, 10, 20)}
    f = {f"ring_{a}_{b}": (total[b] - total[a]) / ((2 * b + 1) ** 2 - (2 * a + 1) ** 2)
         for a, b in ((0, 2), (2, 5), (5, 10), (10, 20))}
    f |= {"west": m[:, :, :20].mean((1, 2)), "east": m[:, :, 21:].mean((1, 2)),
          "south": m[:, :20].mean((1, 2)), "north": m[:, 21:].mean((1, 2))}
    columns = {name: v[t] for name, v in f.items()}
    columns |= {f"{n}_trend": f[n][t] - f[n][t - 2] for n in f if n not in ("east", "south")}
    columns |= {f"lag{k}": m[t - k, 20, 20] for k in range(4)}
    minutes = (times[t] - times[t].astype("datetime64[D]")) / np.timedelta64(1, "m")
    angle = 2 * np.pi * minutes / 1440
    return pd.DataFrame(columns | {"hour_sin": np.sin(angle), "hour_cos": np.cos(angle)})


def scores(prob, truth):
    return {"accuracy": ((prob > 0.5) == truth).mean(), "Brier": ((prob - truth) ** 2).mean()}


times, cloudy = load_data(args.data)
maps = cloudy.cpu().numpy()
train, test = (sample_index(times, s) for s in ("train", "test"))
t_train, t_test = train.cpu().numpy(), test.cpu().numpy()

model = UNet().to(DEVICE)
model.load_state_dict(torch.load(args.model, map_location=DEVICE, weights_only=True))
prob, truth = predict(model, cloudy, test)
now = maps[t_test].astype(np.float32)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(features(maps, times, t_train), maps[t_train + LEAD, SITE, SITE])
prob_lr = logreg.predict_proba(features(maps, times, t_test))[:, 1]

site = (slice(None), SITE, SITE)
table = pd.DataFrame({
    ("site", "persistence"): scores(now[site], truth[site]),
    ("site", "logistic regression"): scores(prob_lr, truth[site]),
    ("site", "U-Net"): scores(prob[site], truth[site]),
    ("whole map", "persistence"): scores(now, truth),
    ("whole map", "U-Net"): scores(prob, truth),
}).T
print(f"{len(t_test)} test samples from {times[t_test[0]]} to {times[t_test[-1]]}")
print(table.round(4).to_string())
table.round(4).to_csv("results.csv")

# Examples for the README: a typical test sample and the one that changes most
change = np.abs(now - truth).mean((1, 2))
order = change.argsort()
examples = {"Typical change": order[len(order) // 2], "Largest change": order[-1]}
fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
for row, (label, i) in zip(axes, examples.items()):
    panels = {"Now": now[i], "U-Net: probability in 1 h": prob[i], "Observed in 1 h": truth[i]}
    for ax, (title, data) in zip(row, panels.items()):
        image = ax.imshow(data, origin="lower", cmap="Blues_r", vmin=0, vmax=1)
        ax.plot(SITE, SITE, "r+", ms=10)
        ax.set(title=title, xticks=[], yticks=[])
    row[0].set_ylabel(f"{label}\n{times[t_test[i]].astype('datetime64[m]')} UTC")
fig.colorbar(image, ax=axes, label="Cloud (1 = cloudy)")
fig.savefig("example.png", dpi=150)
