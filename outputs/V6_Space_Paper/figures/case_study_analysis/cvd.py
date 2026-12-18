import numpy as np, itertools
def lin(c): c=np.array([int(c[i:i+2],16)/255 for i in (1,3,5)]); return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
def oklab(l):
    M1=np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]])
    M2=np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]])
    return M2@np.cbrt(M1@l)
SIM={"normal":np.eye(3),
 "protan":np.array([[0.152286,1.052583,-0.204868],[0.114503,0.786281,0.099216],[-0.003882,-0.048116,1.051998]]),
 "deutan":np.array([[0.367322,0.860646,-0.227968],[0.280085,0.672501,0.047413],[-0.011820,0.042940,0.968881]]),
 "tritan":np.array([[1.255528,-0.076749,-0.178779],[-0.078411,0.930809,0.147602],[0.004733,0.691367,0.303900]])}
def lum(l): return 0.2126*l[0]+0.7152*l[1]+0.0722*l[2]
for pal in (["#e6162d","#ffc800","#1f77b4"],["#e6162d","#ffc800","#3a93e6"],["#e6162d","#ffc800","#4ea3f0","#6e6e6e"]):
    print(pal)
    for a,b in itertools.combinations(pal,2):
        r={k:100*np.linalg.norm(oklab(np.clip(M@lin(a),0,1))-oklab(np.clip(M@lin(b),0,1))) for k,M in SIM.items()}
        print(f"  {a}-{b} " + " ".join(f"{k}={v:5.1f}" for k,v in r.items()))
    print("  contrast vs black:", [round((lum(lin(c))+0.05)/0.05,1) for c in pal])
