import numpy as np,json,subprocess
from pathlib import Path
d=Path('static/data')
def source(ext):return subprocess.check_output(['git','show','4fcd965:static/data/neuron_mouse.'+ext])
m=json.loads(source('json'));b=source('bin');n=m['rig_start']
a=np.stack([np.frombuffer(b,'<i2',3*n,f['xyz_offset']).reshape(n,3) for f in m['frames']])*m['scale']
l=np.stack([np.frombuffer(b,'u1',n,f['lum_offset']) for f in m['frames']])
x,y,z=np.median(a,axis=0).T
keep=(abs(x-.09)<.21)&(y<.165)&(z>.14)&(l.min(0)>0)&(np.ptp(a,axis=0).max(1)>.001)
keep[m['tongue_start']:m['tongue_start']+32]=False
m=json.loads((d/'teaser_video.json').read_text());b=(d/'teaser_video.bin').read_bytes();n=m['rig_start']
a0=np.stack([np.frombuffer(b,'<i2',3*n,f['xyz_offset']).reshape(n,3) for f in m['frames']])
x,y,z=a0[0].T*m['scale'];ids=np.where((abs(x-.09)<.19)&(y<.135)&(z>.165)&(np.ptp(a0,axis=0)==0).all(1))[0]
from scipy.spatial import cKDTree
dist,idx=cKDTree(np.median(a[:,keep],axis=0)).query(a0[0,ids]*m['scale'],k=4)
print(len(ids),keep.sum(),np.percentile(dist[:,0],[0,50,90,100]))
p=a[:,keep][:,idx].mean(2)
p+=.78*(a0[0,ids]*m['scale']-np.median(p,axis=0))
center=np.median(p,axis=0)
delta=p-center
p=center+delta*np.minimum(1,.014/np.maximum(1e-8,np.linalg.norm(delta,axis=2,keepdims=True)))
v=l[:,keep][:,idx].mean(2)
out={'indices':ids.tolist(),'frames':np.concatenate([np.rint(p/m['scale']),v[:,:,None]],axis=2).astype(int).tolist()}
(d/'mouth_motion.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
