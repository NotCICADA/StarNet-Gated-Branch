"""Deep controls on 32x32 images, random initialization and ten classes."""
import torch
from . import starnet as model
ARMS=("S4-32","S4-8")
def build(arm, seed):
    torch.manual_seed(seed)
    if arm == "M":
        return model.build_model("multiply")
    assert arm in ARMS
    net = model.StarNet(depths=(3, 3, 12, 5),
                        strides=(2, 2, 2, 2) if arm == "S4-32" else (1, 2, 2, 2))
    if arm == "S4-32":
        net.stem[0][0].stride = (2, 2)
    net.model_config.update(stem_stride=net.stem[0][0].stride[0], drop_path=0.)
    return net
