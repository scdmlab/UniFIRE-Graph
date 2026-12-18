"""V8 forward pass with optional stop-gradient on the state readout alone."""
import torch
from universal_v8 import Universal as V8

MODES={"stop_af":(True,False),"stop_ba":(False,True),"stop_both":(True,True),"linked":(False,False)}


def route(x,mode):
    assert x.ndim==4 and x.shape[1]==4
    a,b=MODES[mode]
    if not (a or b):
        return x
    if a and b:
        return x.detach()
    channels=x.split(1,1)
    return torch.cat([v.detach() if stop else v for v,stop in zip(channels,(a,b,a,b))],1)


class Universal(V8):
    def __init__(self,kind):
        assert kind in MODES
        super().__init__("message")
        self.gradient_mode=kind
        self.state.register_forward_pre_hook(self.control)

    def control(self,module,args):
        x,=args
        return (route(x,self.gradient_mode),)
