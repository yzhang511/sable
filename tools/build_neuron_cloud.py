"""Run from decoded_work/teaser with the four decoded Mouse A trial archives."""
import base64
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from build_teaser_trials import CLIPS, trial_file, region_masks, clean
from build_tongue_samples import MASKS

data = Path(__file__).resolve().parents[1] / 'static/data'
clip = CLIPS['teaser_video']
meta = json.loads((data/'teaser_video.json').read_text())
blob = (data/'teaser_video.bin').read_bytes()
parts = np.frombuffer(base64.b64decode(json.loads((data/'body_tuning.json').read_text())['cloud_labels']), 'u1')
frames = meta['frames']
n = meta['n_points']
body = np.stack([np.frombuffer(blob,'<i2',3*n,f['xyz_offset']).reshape(n,3) for f in frames])*meta['scale']
light = np.stack([np.frombuffer(blob,'u1',n,f['lum_offset']) for f in frames])
archives = [np.load(trial_file(clip,t)) for t in clip['trials']]
assert [(f['trial'],f['bin']) for f in frames] == [(t,int(b)) for t,a in zip(clip['trials'],archives) for b in a['bins']]
images, poses, raw = [np.concatenate([a[key] for a in archives]) for key in ('images','pose','xyz')]
raw = raw.reshape(len(frames),2,320,320,3)
regions = region_masks(clip)
# Recover the viewer transform from the registered reference cameras.
fixed, valid, nose = clean(raw, poses, regions, clip)
flip = np.array([1,-1,-1])
origin = poses[:,:,None,None,:3,3]
depth = np.linalg.norm(raw-origin,axis=-1)
rays = (raw[5]-origin[5])/depth[5,...,None]
# Viewer transform of teaser_video v16, before join_halves and rebuild_head.
assert meta['version'] == 16
anchor = np.array([.09278983,.17265349,.3981674])
scale = .4754753771786092
rot = np.array([[-.67718182,0,-.73581572],[0,1,0],[.73581572,0,-.67718182]])
# Use individual depth maps, with only a spatial median and frame drift correction.
xyz, lum, sides, labels = [], [], [], []
lookup = cKDTree(body[0,:len(parts)])
for side,(nx,ny) in enumerate(clip['nose']):
    mask = (regions[side]==1)&(valid[:,side].mean(0)>.5)
    y,x = np.where(mask[:210])
    d = median_filter(depth[:,side,:210],(1,5,5))
    patch = np.s_[ny-5:ny+6,nx-5:nx+6]
    fixed_head = (mask & (np.indices(mask.shape)[0]<105))[:210]
    d *= np.median(d[5,fixed_head]/d[:,fixed_head],axis=1)[:,None,None]
    tip = np.median((rays[side,:210]*np.median(d,axis=0)[...,None])[patch].reshape(-1,3),axis=0)
    points = (rays[side,y,x]*d[:,y,x,None]-tip)*flip @ rot / scale + anchor
    typical = np.median(points,axis=0)
    # Retain both views at the seam and reject background at silhouette edges.
    keep = (typical[:,1]>-.075)&(np.abs(typical[:,0]-anchor[0])<.55)&(typical[:,2]>-.8)
    keep &= ((typical[:,0]-anchor[0])*(-1 if side else 1)>-.065)
    keep &= ((x%2==0)&(y%2==0)) | ((abs(x-nx)<34)&(abs(y-ny)<28))
    distance,index = lookup.query(typical)
    keep &= distance<.16
    shade = np.maximum(16,images[:,side,y,x]*.6).astype('u1')
    shade[np.linalg.norm(points-typical,axis=2)>.095] = 0
    xyz.append(points[:,keep]); lum.append(shade[:,keep]); sides.append(np.full(keep.sum(),side,'u1'))
    labels.append(parts[index[keep]])
    if side==0:
        # Preserve the observed lick silhouettes. At depth discontinuities
        # limit the camera-ray displacement to the local mouth thickness.
        meta["tongue_start"] = len(labels[0])
        samples = np.zeros((len(frames),32,3))
        intensity = np.zeros(samples.shape[:2],'u1')
        for k,(row,spans) in MASKS.items():
            yy,xx = np.array([(row+i,j) for i,(a,b) in enumerate(spans) for j in range(a,b+1)]).T
            ray = rays[side,yy,xx]*flip @ rot
            lip = tip*flip @ rot
            mid = lip[0]/ray[:,0]
            distance = np.clip(depth[k,side,yy,xx],mid-.022*scale,mid+.022*scale)
            q = (ray*distance[:,None]-lip)/scale+anchor
            samples[k,:len(q)] = q
            intensity[k,:len(q)] = np.maximum(16,images[k,side,yy,xx]*.6)
        xyz.append(samples); lum.append(intensity); sides.append(np.zeros(32,'u1')); labels.append(np.full(32,3,'u1'))
# Keep synchronized paws, wheel and head plate from the same trial exports.
keep = np.ones(n,bool)
keep[:len(parts)] = (np.median(body[:,:len(parts),1],axis=0)<=-.075) | np.isin(parts,[1,2])
labels.append(parts[keep[:len(parts)]])
xyz.append(body[:,keep]); lum.append(light[:,keep]); sides.append(np.frombuffer(blob,'u1',n)[keep])
points = np.concatenate(xyz,axis=1)
shade = np.concatenate(lum,axis=1)
# Stabilize the two depth maps using a local neighborhood on the same
# surface. Keep the original mouth, lick pixels and lower body in motion.
head_count = sum(map(len, labels[:-1]))
surface = np.arange(head_count)
surface = surface[(surface<meta['tongue_start']) | (surface>=meta['tongue_start']+32)]
rest = np.median(points[:,surface],axis=0)
tree = cKDTree(rest)
dist,near = tree.query(rest,k=15)
weights = np.exp(-(dist/.024)**2)
weights /= weights.sum(1,keepdims=True)
smooth = np.einsum('ij,ijk->ik',weights,rest[near])
motion = np.clip((rest[:,1]-.09)/.06,0,1)
motion = np.maximum(motion,np.clip((.29-rest[:,2])/.1,0,1))
for p,l in zip(points,shade):
    delta = p[surface]-rest
    valid_weights = weights*(l[surface][near]>0)
    valid_weights /= np.maximum(valid_weights.sum(1,keepdims=True),1e-6)
    shift = np.einsum('ij,ijk->ik',valid_weights,delta[near])
    p[surface] = smooth + shift*(1-.78*motion[:,None])
    intensity = l[surface]
    l[surface] = np.where(intensity, .72*intensity+.28*(valid_weights*intensity[near]).sum(1),0)
# Fill holes in the crown and cheeks with samples from the registered
# reference surface, blending their displacement with the nearest raw points.
ref = body[0,:len(parts)]
distance,neighbors = tree.query(ref,k=6)
fill = (ref[:,1]>-.09)&((ref[:,2]<.29)|(ref[:,1]>.16))&(distance[:,0]>.014)&(distance[:,0]<.26)&(light[0,:len(parts)]>0)
fill &= ~np.isin(parts,[1,2,3,5]) | ((ref[:,1]>.16)&(ref[:,2]<.35))
indices = np.flatnonzero(fill)
near = neighbors[fill]
offsets = (points[:,surface[near]]-smooth[near]).mean(axis=2)
extra = ref[indices]+np.clip(offsets,-.012,.012)
points = np.concatenate([points[:,:head_count],extra,points[:,head_count:]],axis=1)
shade = np.concatenate([shade[:,:head_count],light[:,indices],shade[:,head_count:]],axis=1)
sides.insert(-1,np.frombuffer(blob,'u1',n)[indices])
labels.insert(-1,parts[indices])
# Interpolate short gaps inside the crown in the frontal projection.
from scipy.interpolate import LinearNDInterpolator
crown = np.vstack([smooth, ref[indices]])
crown = crown[(crown[:,1]>.12)&(crown[:,2]>-.22)]
grid = np.mgrid[-.04:.20:.008,.17:.39:.008].reshape(2,-1).T
z = LinearNDInterpolator(crown[:,:2],crown[:,2])(grid)
gap = (cKDTree(crown[:,:2]).query(grid)[0]>.009)&np.isfinite(z)
bridge = np.column_stack([grid[gap],z[gap]])
dist, nb = tree.query(bridge,k=8)
bridge = bridge[dist[:,0]<.25]
nb = nb[dist[:,0]<.25]
pos = bridge + np.clip((points[:,surface[nb]]-smooth[nb]).mean(axis=2),-.01,.01)
points = np.concatenate([points[:,:head_count],pos,points[:,head_count:]],axis=1)
tones = np.maximum(16,np.median(shade[:,surface[nb]],axis=2)).astype('u1')
shade = np.concatenate([shade[:,:head_count],tones,shade[:,head_count:]],axis=1)
sides.insert(-2,(bridge[:,0]<anchor[0]).astype('u1'))
labels.insert(-2,np.zeros(len(bridge),'u1'))
points[shade==0] = 0
ids = np.concatenate(sides)
tags = np.concatenate(labels)
print(len(ids),np.bincount(tags),flush=True)
assert np.all(np.bincount(tags,minlength=8)[1:]>0)
meta.update(session='neuron-mouse',file='static/data/neuron_mouse.bin',version=2,n_points=len(ids),
            rig_start=len(tags),wheel_start=meta['wheel_start']+len(ids)-n,
            scale=float(np.max(abs(points))/32767),cloud_labels=base64.b64encode(tags).decode())
out = bytearray(ids.tobytes())
for f,p,l in zip(frames,points,shade):
    out.extend(bytes(-len(out)%4))
    f['xyz_offset'] = len(out)
    out.extend(np.rint(p/meta['scale']).astype('<i2').tobytes())
    f['lum_offset'] = len(out)
    out.extend(l.tobytes())
(data/'neuron_mouse.bin').write_bytes(out)
(data/'neuron_mouse.json').write_text(json.dumps(meta,separators=(',',':'))+'\n')
