"""Train the U-Net. Usage: python train.py data/clm_128.zarr"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import DEVICE, UNet, load_data, make_batch, predict, sample_index

parser = argparse.ArgumentParser()
parser.add_argument("data")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--patience", type=int, default=8)
parser.add_argument("--out", default="unet.pt")
args = parser.parse_args()

torch.manual_seed(0)
times, cloudy = load_data(args.data)
train, val = sample_index(times, "train"), sample_index(times, "val")
model = UNet().to(DEVICE)
print(f"device {DEVICE}, train {len(train)}, val {len(val)}, "
      f"parameters {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
best, waited = np.inf, 0
for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for t in train[torch.randperm(len(train), device=DEVICE)].split(args.batch_size):
        x, y = make_batch(cloudy, t)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(t)

    prob, truth = predict(model, cloudy, val)
    brier = float(((prob - truth) ** 2).mean())
    accuracy = float(((prob > 0.5) == truth).mean())
    print(f"epoch {epoch:3d}  train loss {total / len(train):.4f}  "
          f"val Brier {brier:.4f}  val accuracy {accuracy:.4f}", flush=True)

    # Keep the model with the best validation score and stop when it stalls
    if brier < best:
        best, waited = brier, 0
        torch.save(model.state_dict(), args.out)
    else:
        waited += 1
        if waited >= args.patience:
            break
print(f"best val Brier {best:.4f}, saved to {args.out}")
