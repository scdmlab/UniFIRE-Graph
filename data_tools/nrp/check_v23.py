"""Synthetic schedule check with real model, optimizer, masks, and a restart."""
from copy import deepcopy
import torch
from loss_v2 import objective
from overnight import prepare
from universal_v20 import Universal as V20
from universal_v23 import Universal as V23


def make(cls,kind):
    torch.manual_seed(43)
    model=cls(kind)
    opt=torch.optim.AdamW(model.residual.parameters(),lr=.0015,weight_decay=.01)
    return model,opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12)


def step(run,batch,epoch):
    m,opt,schedule=run
    if isinstance(m,V23):
        m.set_epoch(epoch)
    m.train()
    opt.zero_grad(set_to_none=True)
    x,t,y,v=batch
    out=m(x,t)
    loss=objective(out,y,v,y[:,2:],v[:,2:],None,"bce_dice","arrival",40+epoch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    schedule.step()
    if isinstance(m,V23) and epoch>2:
        assert all(w.grad is None and not w.requires_grad for w in m.residual.active.parameters())
        assert all(opt.state[w]["step"].item()==2 for w in m.residual.active.parameters())
        for branch in (m.residual.scar,m.residual.late):
            assert any(w.requires_grad and w.grad is not None and w.grad.abs().max()>0
                       for w in branch.parameters())
    return out.detach()


def main():
    p,bundle=prepare(23,4,seal=False)
    assert (p["params"],p["trainable"])==(341652,13681)
    worker=bundle["items"][0]["data"]["worker_v23.py"]
    assert 'model.set_epoch(epoch)' in worker and 'af_epoch12=history_af' in worker
    torch.manual_seed(45)
    x=torch.rand(2,5,8,32,40)
    t=torch.rand(2,3,32,40)
    y=(torch.rand(2,7,32,40)<.15).float()
    batch=(x,t,y,torch.ones_like(y))
    for k in p["arms"]:
        original=make(V20,k)
        new=make(V23,k)
        for epoch in (1,2):
            assert torch.equal(step(original,batch,epoch),step(new,batch,epoch))
            for a,b in zip(original[0].parameters(),new[0].parameters()):
                assert torch.equal(a,b)
        active=new[0].active_digest()
        initial=new[0](x,t).detach()
        for epoch in range(3,13):
            if epoch==5:
                resumed=make(V23,k)
                for a,b in zip(new,resumed):
                    b.load_state_dict(deepcopy(a.state_dict()))
            z=step(new,batch,epoch)
            assert torch.equal(initial[:,[0,2]],z[:,[0,2]])
            assert new[0].active_digest()==active
            if epoch>=5:
                assert torch.equal(z,step(resumed,batch,epoch))
                assert resumed[0].active_digest()==active
            if epoch==12:
                assert not torch.equal(initial[:,1],z[:,1])
                assert not torch.equal(initial[:,3:],z[:,3:])
                assert sum(w.numel() for w in new[0].parameters() if w.requires_grad)==11833
    print("V23 checked in memory. First two epochs matched V20. AF frozen through epoch 12, BA and FFPM still updating, exact restart.")


if __name__=="__main__":
    main()
