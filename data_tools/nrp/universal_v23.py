"""V20 with a fixed two-epoch schedule for the AF residual only."""
import hashlib
from universal_v20 import Universal as Integrated


class Universal(Integrated):
    def set_epoch(self,epoch):
        assert 1<=epoch<=12
        for weight in self.residual.active.parameters():
            if epoch>2:
                weight.grad=None
            weight.requires_grad_(epoch<=2)

    def active_digest(self):
        dig=hashlib.sha256()
        for name,tensor in self.residual.active.state_dict().items():
            dig.update(name.encode())
            dig.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return dig.hexdigest()
