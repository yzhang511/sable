"""Extract visible left-camera tongue samples for the neuron panel."""
import json
from pathlib import Path
import sys
import numpy as np

# Rows manually traced in the five sampled frames with positive tongue tracking.
# Each pair is the inclusive horizontal extent of the tongue in a 320px image.
MASKS = {
    1: (107, [(52,54),(51,53),(50,52),(49,51),(49,50),(48,49)]),
    3: (106, [(49,53),(48,52),(47,50),(46,47)]),
    17: (107, [(51,54),(50,53),(49,51),(47,49),(46,47),(46,46)]),
    27: (107, [(51,54),(49,53),(48,51),(47,49),(46,48),(46,46)]),
    37: (104, [(49,52),(48,51),(47,50),(46,49),(46,47)]),
}
samples = {}
for frame, (row, spans) in MASKS.items():
    trial, t = divmod(frame, 10)
    source = Path(sys.argv[1]) / f'video_4b00_t{(0,7,36,10)[trial]}.npz'
    with np.load(source) as archive:
        xyz = archive['xyz'][t].reshape(2,320,320,3)[0]
        image = archive['images'][t,0]
        cameras = archive['pose'][t,:,:3,3]
    y, x = np.array([(row+i, j) for i,(a,b) in enumerate(spans) for j in range(a,b+1)]).T
    # Silhouette depths include background. Intersect the actual rays with
    # the sagittal plane and register the first row to the stable lip surface.
    flip = [1,-1,-1]
    side = (cameras[1]-cameras[0])*flip
    side[1] = 0
    side /= np.linalg.norm(side)
    forward = np.cross([0,1,0], side)
    rays = (xyz[y,x]-cameras[0])*flip
    projected = rays / (rays @ side)[:,None]
    delta = projected - projected[y == row].mean(0)
    # Match the exported muzzle's 0.14 viewer units from nose to lip.
    scale = .14 / abs(delta[y == row+len(spans)-1,1].mean()) * (len(spans)-1)/18
    points = np.column_stack([np.full(len(x),.068), .08+scale*delta[:,1],
                              .287+scale*(delta@forward), np.maximum(16,image[y,x]*.6).round()])
    samples[frame] = points.round(5).tolist()

out = Path(__file__).resolve().parents[1]/'static/data/tongue_samples.json'
out.write_text(json.dumps(samples, separators=(',', ':'))+'\n')
