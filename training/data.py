"""Fixed split and augmentation used in the course runs."""
import torch
from torch.nn import functional as F

def split_indices(labels, split_seed):
    generator = torch.Generator().manual_seed(split_seed)
    train, valid = [], []
    for label in range(10):
        indices = torch.where(labels == label)[0]
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        valid.append(shuffled[:500])
        train.append(shuffled[500:])
    return torch.cat(train), torch.cat(valid)


class Images:
    """Cache uint8 images on the training device and augment each training image independently."""

    def __init__(self, images, labels, device, augment=False):
        self.data = images.to(device)
        self.labels = labels.to(device)
        self.augment = augment
        if augment:
            self.data = F.pad(self.data, (0, 0, 4, 4, 4, 4))
        self.axis = torch.arange(32, device=device)
        self.mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device)
        self.std = torch.tensor([0.2470, 0.2435, 0.2616], device=device)

    def batches(self, batch_size):
        device = self.data.device
        count = len(self.labels)
        order = torch.randperm(count, device=device) if self.augment else torch.arange(count, device=device)
        for ids in order.split(batch_size):
            if self.augment:
                n = len(ids)
                offsets = torch.randint(9, (2, n, 1), device=device)
                y = offsets[0] + self.axis
                flip = torch.rand(n, 1, device=device) < 0.5
                x = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
                pixels = self.data[ids[:, None, None], y[:, :, None], x[:, None, :]]
            else:
                pixels = self.data[ids]
            pixels = (pixels.float().div_(255) - self.mean) / self.std
            yield pixels.permute(0, 3, 1, 2), self.labels[ids]
