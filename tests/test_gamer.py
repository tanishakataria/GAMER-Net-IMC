import sys, shutil, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent.parent/'src'/'imc'))
import imc_common as C, imc_matching as M, gamer as G
rng=np.random.default_rng(3)

# 1 adaptive pairs
d=np.vstack([rng.normal([5,0,0,0],0.3,(12,4)),rng.normal([0,5,0,0],0.3,(12,4)),rng.normal(0,3,(4,4))]); d/=np.linalg.norm(d,axis=1,keepdims=True)
names=[f'i{i}' for i in range(28)]
pa=G.adaptive_pair_selection(d,names,z=1.0,k_min=3,k_max=10,sim_floor=0.5)
intra=sum((int(a[1:])<12)==(int(b[1:])<12) and int(a[1:])<24 and int(b[1:])<24 for a,b in pa)
print('adaptive pairs',len(pa),'intra-cluster fraction',round(intra/len(pa),2))
print('expansion',len(G.expand_pairs_two_hop([('i0','i1'),('i1','i2')],d,names,pa,top_m=2)))

# 2 geometry-aware filter
x=rng.uniform(0,640,(150,2)); k0=x.copy(); k1=x.copy(); k1[:,0]+=rng.uniform(5,40,150)
k0b=np.vstack([k0,rng.uniform(0,640,(60,2))]); k1b=np.vstack([k1,rng.uniform(0,640,(60,2))]); sc=np.r_[np.full(150,.9),np.full(60,.3)]
a,b,F,st=G.geometry_aware_filter(k0b,k1b,sc,(640,480),(640,480),score_min=0.2)
print('geo filter',st, 'F ok',F is not None)

# 3 synthetic scene for cycle test
W,H,f=640,480,500.
K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
def look_at(c,t):
    z=t-c; z/=np.linalg.norm(z); x=np.cross([0,1,0],z); x/=np.linalg.norm(x); y=np.cross(z,x)
    R=np.stack([x,y,z],1).T; return R,-R@c
P=rng.uniform(-1,1,(400,3)); cams=[]
for i in range(6):
    ang=np.deg2rad(-30+60*i/5); c=np.array([6*np.sin(ang),0,-6*np.cos(ang)]); cams.append(look_at(c,np.zeros(3)))
kp={};vis={}
for i,(R,t) in enumerate(cams):
    Xc=P@R.T+t; uv=Xc@K.T; uv=uv[:,:2]/uv[:,2:3]; v=(Xc[:,2]>0)&(uv[:,0]>0)&(uv[:,0]<W)&(uv[:,1]>0)&(uv[:,1]<H)
    kp[f'a{i}']=(uv+rng.normal(0,.3,uv.shape)).astype(np.float32); vis[f'a{i}']=v
edges={};fund={}
nm=list(kp)
for i in range(6):
    for j in range(i+1,6):
        both=np.where(vis[nm[i]]&vis[nm[j]])[0]
        edges[(nm[i],nm[j])]=np.stack([both,both],1).astype(np.uint32)
        m,F=G.ransac_with_model(kp[nm[i]][both],kp[nm[j]][both],1.0); fund[(nm[i],nm[j])]=F
bad=edges[('a0','a5')].copy(); bad[:,1]=rng.permutation(bad[:,1]); edges[('a0','a5')]=bad
fund[('a0','a5')]=None
cy=G.cycle_consistency_scores(edges,kp,fund)
print('good edge a1-a3 score',cy[('a1','a3')],'| corrupted a0-a5 score',cy[('a0','a5')])
w,removed=G.edge_weights({k:len(v) for k,v in edges.items()},cy,tau=0.25)
print('removed edges',removed)

# 4 clustering
ns=[f'n{i}' for i in range(20)]
ws={}
for i in range(8):
    for j in range(i+1,8): ws[(ns[i],ns[j])]=4.0
for i in range(8,15):
    for j in range(i+1,15): ws[(ns[i],ns[j])]=4.0
ws[('n3','n10')]=0.8; ws[('n16','n2')]=0.5
cl,out=G.cluster_scenes(ns,ws,min_cluster=3,min_strength=1.0)
print('clusters',[len(c) for c in cl],'outliers',out)
