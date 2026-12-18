"""Look for exact duplicated model inputs within the 47 development events.

No coordinates are inferred. A sparse exact-patch scan cannot rule out
geographic overlap under resampling, shifts smaller than a pixel, or noise.
"""
from collections import defaultdict,Counter
import hashlib
import itertools
import json
from pathlib import Path
import zipfile
import numpy as np
from folds_overnight import make_folds,validate_folds

OUT=Path(__file__).resolve().parents[2]/"outputs"
DATA=OUT/"nrp_unified_wildfire_v1/input"
SIDE=16
STRIDE=8


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).digest()


def signatures(t):
    # A fast prefilter only. Every match is independently verified by
    # comparing all three float32 channels over the whole patch.
    height,width=(z-SIDE+1 for z in t.shape[-2:])
    z=np.ascontiguousarray(t).view(np.uint32)
    sig=np.zeros((height,width),np.uint64)
    for c,i,j in [(1,0,0),(0,0,15),(1,15,15),(0,15,0),(1,7,8),(0,4,9)]:
        a=z[c,i:i+height,j:j+width]
        np.multiply(sig,np.uint64(1099511628211),out=sig)
        np.bitwise_xor(sig,a,out=sig)
    return sig


def patches(tiles):
    # A stride-8 anchor in either image may match any integral offset in
    # another image. Ignore flat or nearly constant elevation examples.
    lookup=defaultdict(list)
    for e,t in tiles.items():
        h=signatures(t)
        for i,j in itertools.product(range(0,h.shape[0],STRIDE),range(0,h.shape[1],STRIDE)):
            if np.unique(t[0,i:i+SIDE,j:j+SIDE]).size>=16:
                lookup[int(h[i,j])].append((e,i,j))
    keys=np.array(list(lookup),np.uint64)
    found=defaultdict(set)
    for e,t in tiles.items():
        h=signatures(t)
        for i,j in zip(*np.where(np.isin(h,keys))):
            i,j=int(i),int(j)
            for f,u,v in lookup[int(h[i,j])]:
                if e==f:
                    continue
                if not np.array_equal(t[:,i:i+SIDE,j:j+SIDE],tiles[f][:,u:u+SIDE,v:v+SIDE]):
                    continue
                if e<f:
                    found[e,f].add((i,j,u,v))
                else:
                    found[f,e].add((u,v,i,j))
    return found


def pairs(items):
    groups=[]
    for same in items.values():
        if len({e for e,*_ in same})>1:
            groups.append(same)
    return groups


def main():
    rng=np.random.default_rng(42)
    t=rng.random((3,72,72),dtype=np.float32)
    s=rng.random(t.shape,dtype=np.float32)
    s[:,7:31,15:39]=t[:,16:40,32:56]
    known=patches({"a":t,"b":s})
    assert (16,32,7,15) in known["a","b"]
    s[:,7:31,15:39]+=np.float32(.5)
    assert not patches({"a":t,"b":s})
    raw=json.loads((DATA/"manifest.json").read_text(encoding="utf-8-sig"))
    train,dev=raw["train"],raw["val"]
    folds=make_folds(train)
    validate_folds(train,dev,folds)
    groups={e:f"折 {idx}" for idx,f in enumerate(folds) for e in f}
    groups.update({e:"选模" for e in dev})
    images,windows,full,static=(defaultdict(list) for _ in range(4))
    tiles,days={},{}
    for e,anchors in sorted({**train,**dev}.items()):
        with zipfile.ZipFile(DATA/"events"/(e+".zip")) as arc:
            def load(k):
                with arc.open(k+".npy") as fh:
                    return np.load(fh,allow_pickle=False)
            x,t,d=load("image"),load("static"),load("dates")
            assert load("anchors").tolist()==anchors
        assert x.shape==(len(d),8,256,256) and x.dtype==np.float16
        assert t.shape==(3,256,256) and t.dtype==np.float32
        assert np.isfinite(t).all()
        tiles[e]=t
        st=digest(t)
        static[st].append((e,))
        used=sorted({j for a in anchors for j in range(a-9,a+1)})
        days[e]={int(d[j]) for j in used}
        frame={}
        for j in used:
            assert j>=0 and np.isfinite(x[j]).all()
            key=frame[j]=digest(x[j])
            images[key].append((e,int(d[j])))
        for a in anchors:
            for n in (1,2,3,5,8,10):
                key=tuple(frame[j] for j in range(a+1-n,a+1))
                windows[key].append((e,int(d[a]),n))
                full[key,st].append((e,int(d[a]),n))
        del x
    assert sum(map(len,windows.values()))==492*6
    found=patches(tiles)
    common=Counter(z[0][2] for z in pairs(windows))
    complete=Counter(z[0][2] for z in pairs(full))
    lines=["# 训练和验证输入的跨火场重复检查","",
           "仅使用 40 场训练火灾与 7 场选模火灾的本地缓存。按原始截止日和各自的历史长度取末尾连续帧。"
           "对同一火场内的滑动窗口不做重复计数判定。","",
           f"在每个事件内按时间索引去重后，实际用到 {sum(map(len,images.values()))} 帧八波段输入。"
           f"另核验 492 个截止日的 2,952 份多时长输入。跨火场完整单帧内容相同的哈希组数为 {len(pairs(images))}，"
           f"三通道静态栅格完全相同的组数为 {len(pairs(static))}。"
           "使用缓存中连续字节的 SHA256，按帧顺序比较，不要求日历日期相同。","",
           "| 输入长度 | 仅影像相同的跨火场组数 | 影像及静态栅格均相同的跨火场组数 |",
           "| --- | --- | --- |"]
    lines.extend(f"| {n} 天 | {common[n]} | {complete[n]} |" for n in (10,8,5,3,2,1))
    lines.extend(["","## 静态栅格的局部重复","",
                  "在每幅图上以 8 像素为步长取 16×16 小块，要求块内至少有 16 种不同的高程值。"
                  "先用六处栅格值筛选候选，再逐元素比较另一幅图任意整数偏移位置的高程、坡度和地表覆盖。"
                  "已用合成的非整步长偏移做正反例检查。匹配小块相互重叠，数量无法直接转换为重复面积。","",
                  f"47 场火共 1,081 对事件。检出至少一个这样的完全一致小块的事件对为 {len(found)} 对。"])
    if found:
        lines.extend(["","| 事件 A | 分组 | 事件 B | 分组 | 匹配坐标对 | 最常见偏移的匹配数 | 共同输入日期数 |",
                      "| --- | --- | --- | --- | --- | --- | --- |"])
        for (e,f),matches in sorted(found.items()):
            c=Counter((u-i,v-j) for i,j,u,v in matches)
            lines.append(f"| {e} | {groups[e]} | {f} | {groups[f]} | {len(matches)} | "
                         f"{max(c.values())} | {len(days[e]&days[f])} |")
    lines.extend(["","该检查只能识别完全相同的输入或上述采样条件下完全相同的小块。"
                  "缓存没有用于此检查的地理坐标。重采样、亚像素偏移、边缘交叠或数值噪声都可能导致漏检。"
                  "不能由此认定各火场在地理位置上互相独立，也不能仅凭静态匹配断定发生标签泄漏。",""])
    dest=OUT/"wildfire_night_20261215/INPUT_AUDIT.md"
    dest.write_text("\n".join(lines),encoding="utf8")
    print("Complete duplicated frame groups",len(pairs(images)),"static",len(pairs(static)),
          "windows",dict(common),"including static",dict(complete),"patch event pairs",len(found))


if __name__=="__main__":
    main()
