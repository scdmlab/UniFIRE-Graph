"""In-memory V8 compatibility, intervention and gradient checks for V27."""
import torch
from torch.nn import functional as F
from universal_v27 import select_state,Universal,V8,MODES


def check():
    torch.set_num_threads(2)
    p=torch.zeros((1,2,16,16))
    p[0,0,0,0]=.5
    p[0,1,9,10]=.9
    def fields(z,mode):
        return select_state(torch.cat((z,F.max_pool2d(z,9,1,4)),1),mode)
    for kind,(a,b) in MODES.items():
        m=fields(p,kind)
        assert torch.equal(m[:,:2],p)
        expected=p.clone()
        if a:
            expected[:,0,:5,:5]=.5
        if b:
            expected[:,1,5:14,6:15]=.9
        assert torch.equal(m[:,2:],expected)
        for rot in range(4):
            for reverse in (True,False):
                def transform(x):
                    return torch.rot90(x.flip(-1) if reverse else x,rot,(-1,-2))
                assert torch.equal(fields(transform(p),kind),transform(m))
        grad_input=p.clone().requires_grad_()
        z=fields(grad_input,kind)
        grad,=torch.autograd.grad(z[0,2,2,3]+z[0,3,12,12],grad_input)
        assert grad.sum()==2
        assert grad[0,0,0,0]==a and grad[0,0,2,3]==(not a)
        assert grad[0,1,9,10]==b and grad[0,1,12,12]==(not b)
    for seed in [42,43,45]:
        torch.manual_seed(seed)
        original=V8("message")
        models={}
        for key in MODES:
            torch.manual_seed(seed)
            m=models[key]=Universal(key)
            assert list(original.state_dict())==list(m.state_dict())
            for q,r in zip(original.parameters(),m.parameters(),strict=True):
                assert torch.equal(q,r)
        if seed!=42:
            continue
        for d in [10,8,5,3,2,1]:
            x=torch.rand(2,d,8,32,40)
            t=torch.rand(2,3,32,40)
            original.zero_grad(set_to_none=True)
            y=original(x,t)
            up=torch.randn_like(y)
            y.backward(up)
            for mode,model in models.items():
                model.zero_grad(set_to_none=True)
                out=model(x,t)
                assert torch.equal(out[:,:2],y[:,:2])
                assert torch.equal(out[:,2:],y[:,2:])==(mode=="both")
                out.backward(up)
                for left,right in zip(original.parameters(),model.parameters(),strict=True):
                    assert right.grad is not None and torch.isfinite(right.grad).all()
                    if mode=="both":
                        assert torch.equal(left.grad,right.grad)
                # Growth must still backpropagate into both current-state heads.
                model.zero_grad(set_to_none=True)
                model(x,t)[:,2:].square().mean().backward()
                for head in [model.af,model.ba]:
                    assert sum(p.grad.abs().sum() for p in head.parameters())>0
    print("V27 passed exact V8 both FWD/BWD, 12 initializations, six lengths, AF/BA gradients, state radius, D4 and edge path checks.")


if __name__=="__main__":
    check()
