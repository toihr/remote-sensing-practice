"""Cut a 128 x 128 window out of the MSG cloud mask GRIB files and store it as Zarr.

Runs on Linux, in WSL or in Docker (see docker-compose.yml). pygrib has no Windows wheels.
Usage: python convert_to_zarr.py <folder with .grb files> <output.zarr>
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pygrib
import xarray as xr

R, C = 3354, 1637   # site in the full disk grid, same as in "prepare data.ipynb"
HALF = 64           # after the x flip the site is at [64, 64]


def read_window(path):
    try:
        with pygrib.open(str(path)) as f:
            msg = f[1]
            window = msg.values[R - HALF:R + HALF, C - HALF + 1:C + HALF + 1]
            window = np.ma.filled(window, 3)[:, ::-1]   # 3 = no data
            return np.datetime64(msg.analDate, "ns"), window.astype(np.int8)
    except Exception as err:
        print(f"skipped {path}: {err}", flush=True)
        return None


def main(src, dst):
    files = sorted(Path(src).rglob("*.grb"))
    if not files:
        sys.exit(f"No .grb files found in {src}")
    results = []
    with Pool() as pool:
        for i, result in enumerate(pool.imap(read_window, files, chunksize=8), 1):
            if result is not None:
                results.append(result)
            if i % 250 == 0:
                print(f"{i}/{len(files)}", flush=True)
    if not results:
        sys.exit("No file could be read")

    times, windows = zip(*results)
    clm = xr.DataArray(np.stack(windows), dims=("time", "y", "x"),
                       coords={"time": np.array(times)}, name="clm",
                       attrs={"classes": "0 clear water, 1 clear land, 2 cloud, 3 no data"})
    clm = clm.sortby("time").drop_duplicates("time")
    # Small time chunks: one chunk is one day
    clm.to_dataset().to_zarr(dst, mode="w", encoding={"clm": {"chunks": (96, 128, 128)}})
    print(f"{clm.sizes['time']} time steps written to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
