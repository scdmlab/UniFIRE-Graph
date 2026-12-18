"""An independent convolutional implementation of V6 Space from V6 Self."""
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from evidence_v6 import evidence
from universal_v6 import Universal
from report_v24 import folder,read,DAYS


def mean(x):
    # Unweighted sum for each channel plus a separate image-boundary degree.
    c=x.shape[1]
    total=F.conv2d(x,x.new_ones(c,1,3,3),padding=1,groups=c)
    n=F.conv2d(torch.ones_like(x[:,:1]),x.new_ones(1,1,3,3),padding=1)
    return total/n


def convert(image,terrain,a,b,r):
    hot=a[:,4:5]
    temp=image[:,-1,[3,6]]
    bg=(1-hot).square()
    contrast=a[:,2:4]+(temp*mean(bg)-mean(temp*bg))/(mean(bg)+.1)
    support=(mean(hot**2)+.05*hot)/(mean(hot)+.05)
    scar=b+.5*(b-mean(b))
    z,s=terrain[:,:2].split(1,1)
    gate=.5*(-8*(z-mean(z)).abs()-(s-mean(s)).abs()).exp()
    fields=r[:,4:8]
    return (torch.cat((a[:,:2],contrast,support,a[:,5:]),1),scar,
            torch.cat((r[:,:4],fields+gate*(mean(fields)-fields)),1))


@torch.inference_mode()
def main():
    assert __debug__
    torch.set_num_threads(2)
    torch.manual_seed(331)
    p=read(folder(6)/"plan.json")
    assert p["id"]=="e808e98cf344cbd2"
    for name in ("universal_v6.py","evidence_v6.py","graph_v2.py"):
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==p["files"][name]
    for kind in ("self","space"):
        m=Universal(kind)
        assert not m.graph4.use_graph and not m.graph8.use_graph
        assert sum(p.numel() for p in m.parameters())==324007
    mismatch=0.
    duplicate=0.
    def same(a,b):
        nonlocal duplicate
        duplicate=max(duplicate,(a-b).abs().max().item())
        torch.testing.assert_close(a,b,rtol=0,atol=5e-7)
    tests=0
    for h,w in ((32,40),(33,37),(256,256)):
        for d in DAYS:
            x=torch.rand(1,d,8,h,w)
            # Exercise low, high and mixed day/night thermal fields.
            x[:,:,:,:h//4]=0
            x[:,:,3,-h//4:]=1
            x[:,:,4,-h//4:]=0
            t=torch.rand(1,3,h,w)
            self_features=evidence(x,t,"self")
            space_features=evidence(x,t,"space")
            for a,b in zip(convert(x,t,*self_features),space_features,strict=True):
                torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-6)
                mismatch=max(mismatch,(a-b).abs().max().item())
            for a,b,r in (self_features,space_features):
                same(r[:,4],r[:,5])
                same(r[:,6],r[:,7])
                if d<=3:
                    same(r[:,1],r[:,2])
                if d==1:
                    for part in (a[:,5:],r[:,:4],r[:,4:]):
                        same(part,part[:,:1].expand_as(part))
            tests+=1
    assert tests==18
    print(f"V6 Self and Space, {tests} synthetic tests, convolution max error {mismatch:.8g}. Redundant channels max error {duplicate:.8g}.")


if __name__=="__main__":
    main()
