"""Single-checkpoint integration of present-state and future-growth residuals."""
import torch
from torch import nn
from universal_v8 import Universal as Message
from universal_v14 import Scar
from universal_v17 import Readout as Late
from universal_v19 import Readout as Active


# BA aggregation, D2-D5 aggregation, corrected-state link to the late residual.
ARMS={
    "node":    ("node",     "node",    "linked"),
    "uniform": ("uniform",  "uniform", "linked"),
    "scar":    ("transport","node",    "linked"),
    "fire":    ("node",     "burn",    "linked"),
    "joint":   ("transport","burn",    "linked"),
    "detach":  ("transport","burn",    "detach"),
    "fixed":   ("transport","burn",    "fixed"),
}


class Residuals(nn.Module):
    def __init__(self,kind):
        super().__init__()
        scar,front,self.link=ARMS[kind]
        self.active=Active("node")
        self.scar=Scar(scar)
        self.late=Late(front)

    def prior(self,base,now):
        if self.link=="fixed":
            return base
        if self.link=="detach":
            now=now.detach()
        return torch.cat((now,base[:,2:]),1)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base=Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.residual=Residuals(kind)

    def forward(self,image,terrain):
        self.base.eval()
        af_inputs,front_inputs=[],[]
        ha=self.base.af.register_forward_pre_hook(lambda m,x:af_inputs.append(x[0]))
        hf=self.base.front.register_forward_pre_hook(lambda m,x:front_inputs.append(x[0]))
        try:
            with torch.no_grad():
                base=self.base(image,terrain).float()
        finally:
            ha.remove()
            hf.remove()
        a,=af_inputs
        f,=front_inputs
        # Only adjust the 24 latent features before the frozen active classifier.
        delta=self.residual.active(image[:,-1],base,a).to(a.dtype)
        af=self.base.af(torch.cat((a[:,:24]+delta,a[:,24:]),1)).float()
        ba=base[:,1:2]+self.residual.scar(image,terrain,base)
        now=torch.cat((af,ba),1)
        # No new inputs to V8's original state embedding or D1. The updated
        # current maps can control both local context and the new patch graph.
        prior=self.residual.prior(base,now)
        change=self.residual.late(image,terrain,prior,f)
        growth=self.base.front(f+change.to(f.dtype)).float()
        return torch.cat((now,base[:,2:3],growth[:,1:]),1)
