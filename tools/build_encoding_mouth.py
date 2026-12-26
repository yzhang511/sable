"""Export Mouse A's two-camera muzzle cloud before the static head rebuild.

Run from the site root with the directory of build_teaser_trials.py trial archives.
"""
import json
from PIL import Image, ImageDraw
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

out = Path('static/data')
source = json.loads((out / 'teaser_video.json').read_text())
left, top, size = 25, 48, 108
# Visible extensions toward the spout, traced in the 320px left camera.
# Stop at the lip and exclude the reflective metal tip.
extensions = {
    1: [(72,130),(80,131),(79,137),(76,139),(73,139),(73,134)],
    2: [(73,124),(80,126),(79,129),(75,128)],
    3: [(74,125),(81,126),(81,130),(76,130)],
    17: [(76,127),(84,128),(84,132),(79,132)],
    18: [(73,126),(82,128),(82,132),(76,132)],
    19: [(73,124),(81,125),(80,129),(75,128)],
    27: [(75,126),(82,127),(81,130),(77,130)],
    28: [(73,126),(80,126),(80,131),(75,130)],
    29: [(71,127),(81,128),(81,134),(77,135),(73,133)],
    37: [(73,125),(81,126),(81,130),(75,129)],
    38: [(72,125),(81,126),(80,130),(75,129)],
    39: [(73,126),(81,127),(80,131),(75,130)],
}

# Use the same reference pose for all frames of this head-fixed animal.
archives = [np.load(Path(sys.argv[1])/f'video_4b00_t{t}.npz')
            for t in dict.fromkeys(f['trial'] for f in source['frames'])]
poses = archives[0]['pose'][5]
flip = np.array([1,-1,-1])
forward = (poses[:,:3,3].mean(0)*flip - [.07488936,.07174269,-.52988866])
forward[1] = 0
forward /= np.linalg.norm(forward)
rot = np.stack([np.cross([0,1,0],forward),[0,1,0],forward]).T
rng = np.random.default_rng(47)
scale = 1/8192
views = []
for side,(left,top,nx,ny) in enumerate([(25,48,48,89),(212,55,291,96)]):
    u,v = np.meshgrid(np.arange(size)+left,np.arange(size)+top)
    light = np.concatenate([a['images'][:,side] for a in archives])[:,top:top+size,left:left+size]
    raw = np.concatenate([a['xyz'].reshape(-1,2,320,320,3)[:,side,top:top+size,left:left+size] for a in archives])
    origins = np.concatenate([a['pose'][:,side,:3,3] for a in archives])
    vectors = raw-origins[:,None,None]
    depth = np.linalg.norm(vectors,axis=-1)
    rays = (vectors[5]/depth[5,...,None])*flip @ rot
    sign = 1 if side==0 else -1
    back = sign*(u-nx)
    below = v-ny
    tube = ((v>=123)&(u<=np.minimum(72,v-56)) if side==0 else
            (v>=129)&(u>=np.maximum(273,412-v)))
    mask = (light>29)&~tube
    cheek = (back>17)&(back<35)&(abs(below)<10)
    depth /= np.median(depth[:,cheek],axis=1)[:,None,None]
    smooth = median_filter(depth,(1,5,5))
    weight = gaussian_filter(mask.astype(float),(0,2,2))
    smooth = gaussian_filter(smooth*mask,(0,2,2))/np.maximum(.001,weight)
    tip = (abs(back)<4)&(abs(below)<4)
    origin = np.median(rays[tip]*np.median(smooth[:,tip],axis=0)[:,None],axis=0)
    # Limit depth swings at the silhouette, where the decoder sees background.
    mid = origin[0]/rays[...,0]
    d = np.clip(smooth,mid-.18,mid+.004)
    # Estimate a robust depth field across the registered head.
    stable = np.ma.median(np.ma.array(d,mask=~mask),axis=0).filled(np.nan)
    good = np.isfinite(stable)
    baseline = gaussian_filter(np.where(good,stable,0),5)/np.maximum(gaussian_filter(good.astype(float),5),.00001)
    delta = np.clip(d-baseline,-.012,.012)
    d = baseline + .35*gaussian_filter(delta,(0,2,2))
    coords = (rays*d[...,None]-origin)*12
    # Distribute samples continuously from the silhouette to each cheek.
    solid = gaussian_filter(mask.astype(float),(0,2,2))>.49
    edge = np.argmax(solid if side==0 else solid[:,:,::-1],axis=2)
    edge = np.where(solid.any(axis=2),edge,0)
    edge = np.where(side==0,edge,size-1-edge)
    edge = gaussian_filter(edge.astype(float),(0,1.2))
    # Keep isolated strands and the wheel from displacing the cheek boundary.
    edge = np.where(below[:,0]<28, np.median(edge,axis=0), edge)
    across = np.maximum(0,sign*(u-left-edge[:,:,None]))
    width = .013*across + .16*(1-np.exp(-across/10))
    width *= 1-.32*np.clip((below-25)/13,0,1)
    lateral = np.maximum(0,sign*coords[...,0])
    blend = np.clip(across/30,0,1)
    coords[...,0] = sign*(width + .23*blend*(lateral-width))
    coords[...,2] = .65*coords[...,2] - .35*(.02*back + .006*abs(below))
    coords[...,1] = -.023*below + .15*(coords[...,1]+.023*below)
    # Shared depth along the center seam, fading to measured cheek depths.
    ridge = -.011*np.abs(below) - .012*np.maximum(below-12,0) - .012*across
    coords[...,2] = ridge + .68*blend * (coords[...,2]-ridge)
    coords += rng.uniform(-.009,.009,(size,size,3))
    nose = (back**2+below**2)<38
    hairs = (below>=9)&(below<=26)&(back<.75*(below-9)-2)&(back>-20)
    keep = (rng.random(u.shape)<.57)|hairs|((below>33)&(back<36))
    # Exclude the upper cheek and eye region in both camera crops.
    keep &= (back < 40) | (below > -8 + .22*(back-40))
    # Retain the camera silhouette of fine strands and the moving lower lip.
    coords[:,hairs,0] += sign*.018*np.maximum(0,.75*(below[hairs]-9)-back[hairs]-3)
    coords[:,hairs,2] += .012*np.maximum(0,.75*(below[hairs]-9)-back[hairs]-3)
    mask &= keep & (back>-16) & (below<53)
    mask &= ~((below>37)&(back>43))
    mask &= ~((below>43)&(back>34))
    mask &= ~((below>29)&(back<10))
    lum = np.where(mask,np.clip(light*.48+23,16,109),0).astype('u1')
    views.append((coords[:,keep],lum[:,keep],nose[keep],hairs[keep],u[keep],v[keep]))
ids = np.concatenate([np.full(len(a[2]),side,'u1') for side,a in enumerate(views)])
points,lum,nose,hairs,u,v = [np.concatenate(pair,axis=1 if i<2 else 0) for i,pair in enumerate(zip(*views))]
n = len(ids)
blob = bytearray(ids.tobytes())
rows = []
for k,f in enumerate(source['frames']):
    valid = lum[k]>0
    face = {name: np.flatnonzero(region & valid).tolist() for name,region in [('nose',nose),('whiskers',hairs)]}
    if k in extensions:
        outline = Image.new('L',(320,320))
        ImageDraw.Draw(outline).polygon(extensions[k],fill=1)
        face['tongue'] = np.flatnonzero((ids==0)&valid&(np.asarray(outline)[v,u]>0)).tolist()
    points[k,~valid] = 0
    blob.extend(bytes(-len(blob)%2))
    rows.append(dict(face=face,trial=f['trial'],bin=f['bin'],xyz_offset=len(blob),lum_offset=len(blob)+6*n))
    blob.extend(np.rint(points[k]/scale).clip(-32767,32767).astype('<i2').tobytes())
    blob.extend(lum[k].tobytes())
print(n,np.percentile(points[lum>0],[1,50,99],axis=0))
meta = dict(session='enc-mouth',version=8,file=str(out/'enc-mouth.bin'),n_points=n,
            rig_start=n,wheel_start=n,scale=scale,zoom=2.65,frames=rows)
(out/'enc-mouth.bin').write_bytes(blob)
(out/'enc-mouth.json').write_text(json.dumps(meta))
