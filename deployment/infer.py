"""Predict a CIFAR-10 class from a local RGB image."""
import argparse
import numpy as np
from PIL import Image
from .utils import norm, session


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("onnx")
    p.add_argument("image")
    a = p.parse_args()
    with Image.open(a.image) as im:
        x = np.array(im.convert("RGB").resize((32,32),Image.Resampling.BILINEAR))
    scores = session(a.onnx).run(["logits"], {"images":norm(x[None])})[0]
    assert scores.shape == (1,10) and np.isfinite(scores).all()
    print("airplane automobile bird cat deer dog frog horse ship truck".split()[scores.argmax()])


if __name__ == "__main__":
    main()
