"""Restore three figure crops from the official training archive, without distributing images."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from training.input import dataset


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    a = p.parse_args()
    x, y, _, val = dataset(10, a.data)
    ids = np.array([1121,4139,649])
    assert np.isin(ids,val.numpy()).all()
    np.savez("results/data/examples.npz",ids=ids,rgb=x[ids].numpy())
    Path("runs").mkdir(exist_ok=True)
    Image.fromarray(x[1121].numpy()).save("runs/cat.png")
