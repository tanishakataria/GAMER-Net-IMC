import numpy as np, pandas as pd, cv2, sys, h5py
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent.parent/'src'/'imc'))
import imc_common as C

rng=np.random.default_rng(0)
temporary = TemporaryDirectory(prefix="imc-synthetic-")
root = Path(temporary.name)
(root / "imgs").mkdir()
W,H,f=640,480,500.
K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
def look_at(c,target):
    z=(target-c); z/=np.linalg.norm(z); x=np.cross([0,1,0],z); x/=np.linalg.norm(x); y=np.cross(z,x)
    Rcw=np.stack([x,y,z],1); R=Rcw.T; t=-R@c; return R,t
scenes=[]
names=[];kps={};gt=[]
def make_scene(center,n_cams,tag,npts=500):
    P=center+rng.uniform(-1,1,(npts,3))
    cams=[]
    for i in range(n_cams):
        ang=np.deg2rad(-30+60*i/(n_cams-1))
        c=center+np.array([6*np.sin(ang),rng.uniform(-.5,.5),-6*np.cos(ang)])
        R,t=look_at(c,center); cams.append((R,t))
    return P,cams
data=[]
for tag,center,nc in [('A',np.array([0,0,0.]),8),('B',np.array([30,0,0.]),6)]:
    P,cams=make_scene(center,nc,tag)
    for i,(R,t) in enumerate(cams):
        nm=f'{tag}_{i:02d}.png'; names.append(nm)
        Image.fromarray(np.full((H,W,3),128,np.uint8)).save(root/'imgs'/nm)
        Xc=(R@P.T).T+t; uv=(K@Xc.T).T; uv=uv[:,:2]/uv[:,2:3]
        vis=(Xc[:,2]>0)&(uv[:,0]>0)&(uv[:,0]<W)&(uv[:,1]>0)&(uv[:,1]<H)
        data.append((tag,nm,uv+rng.normal(0,.3,uv.shape),vis,R,t))
for nm in ['out_0.png','out_1.png']:
    names.append(nm); Image.fromarray(rng.integers(0,255,(H,W,3),dtype=np.uint8)).save(root/'imgs'/nm)
    data.append(('O',nm,rng.uniform(0,[W,H],(200,2)),np.ones(200,bool),None,None))
keypoints={d[1]:d[2].astype(np.float32) for d in data}
matches={}
for i in range(len(data)):
    for j in range(i+1,len(data)):
        a,b=data[i],data[j]
        if a[0]!=b[0] or a[0]=='O': continue
        both=np.where(a[3]&b[3])[0]
        if len(both)>=15: matches[(a[1],b[1])]=np.stack([both,both],1).astype(np.uint32)
print('pairs',len(matches))
models=C.sfm_from_arrays(root/'imgs',names,keypoints,matches,root/'sfm',num_threads=2)
print('models',{k:v.num_reg_images() for k,v in models.items()})
pred=C.models_to_predictions(models,names)
df=C.predictions_to_dataframe('syn',names,pred)
print(df.scene.value_counts())
for r in df[df.scene!='outliers'].head(2).itertuples():
    R=np.array([float(x) for x in r.rotation_matrix.split(';')]).reshape(3,3); print(r.image,np.round(R@R.T,3).tolist()[0])
# hloc-style h5 roundtrip
with h5py.File(root/'f.h5','w') as f:
    for n,k in keypoints.items(): f.create_group(n).create_dataset('keypoints',data=k)
with h5py.File(root/'m.h5','w') as m:
    for (a,b),arr in matches.items():
        n0=len(keypoints[a]); m0=-np.ones(n0,int); m0[arr[:,0]]=arr[:,1]
        g=m.require_group(a).create_group(b); g.create_dataset('matches0',data=m0)
kp2,m2=C.load_hloc_arrays(root/'f.h5',root/'m.h5',list(matches.keys()))
print('roundtrip equal',all((m2[k]==matches[k]).all() for k in matches), len(m2))
# relaxed options
models2=C.sfm_from_arrays(root/'imgs',names,keypoints,matches,root/'sfm2',mapper_options={'mapper':{'abs_pose_min_num_inliers':15,'abs_pose_min_inlier_ratio':0.15}},num_threads=2)
print('relaxed ok',{k:v.num_reg_images() for k,v in models2.items()})
# metric parse
txt="ETs: score=23.53% (mAA=15.38%, clusterness=50.00%)\nAverage over all datasets: score=23.53% (mAA=15.38%, clusterness=50.00%)\n"
print(C.parse_metric_output(txt))
