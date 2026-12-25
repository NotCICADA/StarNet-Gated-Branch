"""Architecture identifiers follow the tables in the course paper."""
import copy

import torch

from . import starnet, paired, gated_triple, wide_multiply, s4, cifar100

BASE = dict(M="multiply", S="add", A="triple", B="eca", AB="triple_eca", R="resnet18")
ARMS = (*BASE, "G", "W", "P", "Z", "L", *s4.ARMS)


def build(arm, seed, classes=10, matched=False):
    if classes == 100:
        if arm not in ("M", "A", "G", "W"):
            raise ValueError("CIFAR-100 arms: M, G, A, W")
        return cifar100.build(arm, seed)
    if classes != 10 or arm not in ARMS:
        raise ValueError((classes, arm))
    if matched and arm not in ("M", "G", "P", "Z", "L"):
        raise ValueError("Use --matched only for CIFAR-10 M/G or its P/Z/L controls.")
    if arm == "L":
        from .learnable import convert
        return convert(paired.init(seed)[1])
    torch.manual_seed(seed)
    if arm in ("P", "Z") or (arm == "G" and matched):
        _, net = paired.init(seed)
        if arm == "Z":
            for block in gated_triple.blocks(net):
                torch.nn.init.zeros_(block.branch3.weight)
                torch.nn.init.zeros_(block.branch3.bias)
        return net
    if arm == "G":
        return gated_triple.build()
    if arm == "W":
        return wide_multiply.build()
    if arm in s4.ARMS:
        return s4.build(arm, seed)
    return starnet.build_model(BASE[arm])


def prune(g, keep=()):
    """Build D with no third projections. keep=(1,2) or (3,4,5) for staged deletion."""
    keep = set(keep)
    blocks = gated_triple.blocks(g)
    if len(blocks) != 5 or not all(isinstance(b, gated_triple.GatedBlock) for b in blocks):
        raise ValueError("Deletion needs a five-block gated parent")
    if not keep <= set(range(1, 6)):
        raise ValueError("Unknown block")
    # Model construction must not change training or augmentation RNG streams.
    with torch.random.fork_rng(devices=[]):
        d = starnet.StarNet(num_classes=g.head.out_features)
    d.load_state_dict(paired.common(g), strict=True)
    j = 0
    for stage in d.stages:
        for i in range(1, len(stage)):
            j += 1
            if j in keep:
                stage[i] = copy.deepcopy(blocks[j-1])
    return d.to(next(g.parameters()).device).eval()


def load(path, device="cpu", variant="full"):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    cfg = cp["config"]
    net = build(cfg["arm"], cfg["seed"], cfg["classes"], cfg["matched"])
    net.load_state_dict(cp["model"], strict=True)
    if cfg["arm"] == "P":
        for b in gated_triple.blocks(net):
            b.alpha = cp["alpha"]
    if variant != "full":
        keep = {"D": (), "early": (1, 2), "late": (3, 4, 5)}
        keep.update({f"no_{i}": tuple(j for j in range(1, 6) if j != i)
                     for i in range(1, 6)})
        net = prune(net, keep[variant])
    return net.eval().to(device, memory_format=torch.channels_last), cp
