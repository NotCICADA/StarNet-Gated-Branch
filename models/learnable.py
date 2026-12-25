"""One bounded, trainable strength per Star block. Initialize from matched G."""
import torch
from .gated_triple import GatedBlock


class LearnedBlock(GatedBlock):
    def __init__(self, fixed):
        super().__init__(fixed, .5)
        del self.alpha
        self.theta = torch.nn.Parameter(torch.zeros(()))

    def strength(self):
        return self.theta.sigmoid()

    def gate(self, c):
        return 1. + self.strength() * torch.tanh(c)


def convert(net):
    for stage in net.stages:
        for i in range(1, len(stage)):
            stage[i] = LearnedBlock(stage[i])
    return net
