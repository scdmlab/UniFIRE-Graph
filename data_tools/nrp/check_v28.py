"""Independent graph-theoretic checks, then in-memory NRP plan smoke test."""
from collections import deque
import numpy as np
import torch
from torch.nn import functional as F
from universal_v28 import RADII,aggregate
from overnight import prepare


def reachable(source,capacity):
    """At a fixed capacity threshold, a shortest directed path suffices."""
    h,w=source.shape
    out=np.zeros((len(RADII),h,w),dtype=np.float32)
    for level in sorted(set(source.flatten())|set(capacity.flatten())):
        if not level:
            continue
        dist=np.full((h,w),999,dtype=int)
        dist[source>=level]=0
        queue=deque(zip(*np.where(source>=level)))
        while queue:
            i,j=queue.popleft()
            for a in range(max(0,i-1),min(h,i+2)):
                for b in range(max(0,j-1),min(w,j+2)):
                    if capacity[a,b]>=level and dist[a,b]>dist[i,j]+1:
                        dist[a,b]=dist[i,j]+1
                        queue.append((a,b))
        for k,r in enumerate(RADII):
            out[k][dist<=r]=level
    return out


def check():
    torch.set_num_threads(2)
    torch.manual_seed(840)
    s=torch.randint(0,10,(2,2,11,17)).float()/10
    cap=torch.randint(0,10,(2,1,11,17)).float()/10
    # Make half of the source maps sparse enough to exercise long paths.
    s[:,1]=torch.where(s[:,1]>=.9,s[:,1],0.)
    modes=("node","uniform","pool","terminal","path")
    m={kind:aggregate(s,cap,kind) for kind in modes}
    y=m["path"].view(2,3,2,11,17)
    for i in range(2):
        for j in range(2):
            ref=reachable(s[i,j].numpy(),cap[i,0].numpy())
            np.testing.assert_array_equal(ref,y[i,:,j].numpy())
    assert (y[:,1:]>=y[:,:-1]).all()
    assert torch.equal(m["terminal"][:,:2],m["path"][:,:2])
    assert (m["node"]<=m["path"]).all() and (m["path"]<=m["terminal"]).all()
    assert (m["terminal"]<=m["pool"]).all()
    assert torch.equal(aggregate(s,torch.ones_like(cap),"path"),m["pool"])
    assert torch.equal(aggregate(s,torch.zeros_like(cap),"path"),m["node"])
    for idx,r in enumerate(RADII):
        assert torch.equal(m["pool"][:,2*idx:2*idx+2],F.max_pool2d(s,2*r+1,1,r))
        torch.testing.assert_close(m["uniform"][:,2*idx:2*idx+2],
                                   F.avg_pool2d(s,2*r+1,1,r,count_include_pad=False))
    for name in modes:
        for k in range(4):
            for reverse in (False,True):
                def move(z):
                    return torch.rot90(z.flip(-1) if reverse else z,k,(-1,-2))
                torch.testing.assert_close(aggregate(move(s),move(cap),name),move(m[name]))
    a=torch.zeros(1,2,21,31)
    a[0,0,10,4]=1.
    c=torch.ones_like(a[:,:1])
    c[:,:,:,6]=.2
    for k in ("pool","terminal"):
        assert aggregate(a,c,k)[0,2,10,8]==1.
    z=aggregate(a,c,"path")
    assert z[0,2,10,8]==.2 and not z[0,4,10,-1] and not z[:,1::2].any()
    c[0,0,0,6]=.9
    # A 20-step detour is outside the 15-hop budget, an 8-step one is allowed.
    assert aggregate(a,c,"path")[0,4,10,8]==.2
    c[0,0,6,6]=.9
    z=aggregate(a,c,"path")
    assert z[0,4,10,8]==.9 and z[0,2,10,8]==.2
    print("Independent threshold reachability, D4, wall, detour, radius, node and terminal checks passed.")


if __name__=="__main__":
    check()
    p,bundle=prepare(28,5,seal=False)
    assert p["arms"]==["node","uniform","pool","terminal","path"]
    assert p["frozen_channels"]==[0,1,2] and len(p["rows"])==15
    print("V28 in-memory only",p["id"])
