"""Ablate only the two 9x9 probability channels entering V8's state convolution."""
import torch
from universal_v8 import Universal as V8


MODES = {"center": (False,False), "active": (True,False),
         "burned": (False,True), "both": (True,True)}


def select_state(x, kind):
    assert x.ndim==4 and x.shape[1]==4 and kind in MODES
    if kind=="both":
        return x
    a,b=MODES[kind]
    af,ba,near_af,near_ba=x.split(1,1)
    return torch.cat((af,ba,near_af if a else af,near_ba if b else ba),1)


class Universal(V8):
    def __init__(self,kind):
        assert kind in MODES
        super().__init__("message")
        self.state_mode=kind
        self.state.register_forward_pre_hook(self._select)

    def _select(self,module,args):
        x,=args
        return (select_state(x,self.state_mode),)
