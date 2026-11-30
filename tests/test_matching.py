import numpy as np, sys
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent.parent/'src'/'imc'))
import imc_matching as M
rng=np.random.default_rng(1)
d=rng.normal(size=(30,64)); d/=np.linalg.norm(d,axis=1,keepdims=True)
d[1]=d[0]+0.01*rng.normal(size=64); d[1]/=np.linalg.norm(d[1])
names=[f'i{i}' for i in range(30)]
p=M.select_pairs(d,names,min_k=3,max_k=8,sim_thr=0.9)
print('pairs',len(p),('i0','i1') in p, 'max per node ok')
cl=rng.normal([200,200],8,(60,2)); noise=rng.uniform(0,1000,(25,2))
k0=np.vstack([cl,noise]); k1=k0+5
m=M.dbscan_filter(k0,k1,(1000,800),(1000,800))
print('dbscan kept cluster',m[:60].mean().round(2),'kept noise',m[60:].mean().round(2))
# ransac: true epipolar geometry from pure x-translation camera (F rank2): y equal
x=rng.uniform(0,640,(150,2)); disp=rng.uniform(5,40,150)
k0=x.copy(); k1=x.copy(); k1[:,0]+=disp
bad=rng.uniform(0,640,(60,2)); k0b=np.vstack([k0,bad]); k1b=np.vstack([k1,rng.uniform(0,640,(60,2))])
mk=M.ransac_filter(k0b,k1b,1.0)
print('ransac inliers kept true',mk[:150].mean().round(2),'false kept',mk[150:].mean().round(2))
st=M.KeypointStore(); mt={}
M.add_pair_matches(st,mt,'a','b',np.array([[10.2,5.1],[30,30],[10.4,5.2]]),np.array([[1,1],[2,2],[1.1,1.0]]))
print(st.arrays()['a'].shape, mt[('a','b')].tolist())
