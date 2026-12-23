"""CIFAR-100 uses shared initialization for all shape-compatible parameters."""
import torch
from torch import nn
from . import starnet as model, gated_triple as r3_model, wide_multiply as r4_model
def common(net):return {k:v for k,v in net.state_dict().items() if ".branch3." not in k}
def build(arm,seed):
    torch.manual_seed(seed)
    base=model.StarNet(num_classes=100)
    if arm=="M":return base
    torch.manual_seed(seed)
    if arm in ("G","A"):
        net=model.StarNet(num_classes=100,third_branch=True)
        if arm=="G":
            for s in net.stages:
                for i in range(1,len(s)):s[i]=r3_model.GatedBlock(s[i],.5)
    else:
        assert arm=="W"
        net=r4_model.WideNet()
        net.head=nn.Linear(256,100)
        net.model_config["num_classes"]=100
    weights=net.state_dict()
    matched={k:v for k,v in base.state_dict().items() if weights[k].shape==v.shape}
    if arm!="W":assert matched.keys()==common(net).keys()
    weights.update(matched)
    net.load_state_dict(weights,strict=True)
    return net
def deleted(net):
    d=model.StarNet(num_classes=100)
    d.load_state_dict(common(net),strict=True)
    return d
