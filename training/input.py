"""Read only verified training members. No test split is used."""
import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import download_url

from .data import Images, split_indices


def dataset(classes, root, download=False):
    cls = {10: CIFAR10, 100: CIFAR100}[classes]
    root = Path(root)
    arc = root / cls.filename
    if not arc.exists() and download:
        download_url(cls.url, str(root), cls.filename, cls.tgz_md5)
    if not arc.exists():
        raise FileNotFoundError(f"Place {cls.filename} in {root} or use --download")
    with arc.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != cls.tgz_md5:
            raise ValueError("CIFAR archive checksum mismatch")
    imgs, labels = [], []
    with tarfile.open(arc, "r:gz") as t:
        for name, md5 in cls.train_list:
            data = t.extractfile(cls.base_folder + "/" + name).read()
            if hashlib.md5(data).hexdigest() != md5:
                raise ValueError(name)
            batch = pickle.loads(data, encoding="latin1")
            imgs.append(batch["data"])
            labels.extend(batch["labels" if classes == 10 else "fine_labels"])
    x = np.vstack(imgs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    y = torch.tensor(labels)
    if classes == 10:
        tr, va = split_indices(y, 2026)
    else:
        g = torch.Generator().manual_seed(2026)
        ids = torch.stack([torch.where(y == k)[0][torch.randperm(500, generator=g)]
                           for k in range(100)])
        tr, va = ids[:, 50:].flatten(), ids[:, :50].flatten()
    assert torch.equal(torch.cat([tr, va]).sort().values, torch.arange(50000))
    assert torch.bincount(y[va]).tolist() == [5000 // classes] * classes
    return torch.from_numpy(x), y, tr, va


def sets(classes, root, device, download=False, small=False):
    x, y, tr, va = dataset(classes, root, download)
    if classes == 100:
        sums, squares = np.zeros(3), np.zeros(3)
        for ids in tr.split(1000):
            a = x[ids].numpy().reshape(-1, 3).astype(np.float64)
            sums += a.sum(0)
            squares += (a*a).sum(0)
        mean = sums / (45000*32*32)
        std = np.sqrt(squares / (45000*32*32) - mean**2)
    if small:
        tr, va = tr[::max(1, len(tr)//32)][:32], va[::max(1, len(va)//32)][:32]
    train = Images(x[tr], y[tr], device, augment=True)
    val = Images(x[va], y[va], device)
    for ds, ids in [(train, tr), (val, va)]:
        ds.ids = ids
        if classes == 100:
            ds.mean, ds.std = [torch.tensor(a/255, device=device, dtype=torch.float32)
                               for a in (mean, std)]
    return train, val
