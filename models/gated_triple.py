"""R3 extension. Preserve the original parameter creation order and state dict names."""
import torch
from torch import nn
from . import starnet as model
ARCH='gated_triple'
VERSION=1
class GatedBlock(model.StarBlock):
    def __init__(self,base,alpha):
        nn.Module.__init__(self)
        assert base.branch3 is not None and base.attention is None
        self.fusion=base.fusion
        self.attention=None
        for name,layer in base.named_children():self.add_module(name,layer)
        self.alpha=float(alpha)

    def gate(self,c):
        return 1.0+self.alpha*torch.tanh(c)

    def forward(self,x):
        h=self.spatial(x)
        p=self.activate(self.branch1(h))*self.branch2(h)
        fused=p*self.gate(self.branch3(h))
        return x+self.spatial_out(self.project(fused))

def build(arch=ARCH,alpha=.5):
    if arch!=ARCH:return model.build_model(arch)
    m=model.build_model('triple')
    for stage in m.stages:
        for j in range(1,len(stage)):
            stage[j]=GatedBlock(stage[j],alpha)
    return m


def blocks(net):
    return [layer for layer in net.modules() if isinstance(layer, model.StarBlock)]
