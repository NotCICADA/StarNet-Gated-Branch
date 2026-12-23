"""W: instantiate each actual layer once, using StarNet's forward and initialization order."""
from torch import nn
from . import starnet as model
from . import gated_triple as r3_model

ARCH='wide_multiply'
H=(174,352,660,660,1386)
C=(32,64,128,128,256)
SIDE=(32,16,8,8,4)

class WideBlock(model.StarBlock):
    def __init__(self,c,h):
        nn.Module.__init__(self)
        self.fusion='multiply'
        self.spatial=model.conv_bn(c,c,7,groups=c)
        self.branch1=nn.Conv2d(c,h,1,bias=True)
        self.branch2=nn.Conv2d(c,h,1,bias=True)
        self.activate=nn.ReLU6()
        self.project=model.conv_bn(h,c,1)
        self.spatial_out=nn.Conv2d(c,c,7,padding=3,groups=c)
        self.branch3=self.attention=None

class WideNet(model.StarNet):
    def __init__(self,hidden=H):
        nn.Module.__init__(self)
        widths=[32,64,128,256];depths=[1,1,2,1];strides=[1,2,2,2]
        self.model_config=dict(widths=widths,depths=depths,strides=strides,hidden=list(hidden),stem_channels=32,num_classes=10)
        self.stem=nn.Sequential(model.conv_bn(3,32,3),nn.ReLU6())
        self.stages=nn.ModuleList()
        prev=32;j=0
        for c,depth,s in zip(widths,depths,strides):
            self.stages.append(nn.Sequential(model.conv_bn(prev,c,3,s),
                *(WideBlock(c,h) for h in hidden[j:j+depth])))
            prev=c;j+=depth
        self.norm=nn.BatchNorm2d(prev)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.head=nn.Linear(prev,10)
        nn.init.trunc_normal_(self.head.weight,std=.02)
        nn.init.zeros_(self.head.bias)

def build(arch=ARCH):
    return WideNet() if arch==ARCH else r3_model.build(arch)
