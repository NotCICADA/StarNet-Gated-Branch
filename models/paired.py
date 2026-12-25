"""Shared initialization from the paired training experiment."""
import torch
from . import starnet as model, gated_triple as r3_model
def common(g):
    return {k:v for k,v in g.state_dict().items() if '.branch3.' not in k and not k.endswith('.theta')}

def init(seed):
    # Recreate legacy M, use that exact initialization for every shared tensor in G.
    torch.manual_seed(seed)
    m=model.build_model('multiply')
    torch.manual_seed(seed)
    g=r3_model.build()
    state=g.state_dict()
    assert common(g).keys()==m.state_dict().keys()
    state.update(m.state_dict())
    g.load_state_dict(state,strict=True)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in common(g).items())
    return m,g
