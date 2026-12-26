"""Export the spike decoder's left-camera mouth points before the static head rebuild.

Run from the site root with the directory of build_teaser_trials.py trial archives.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

out = Path('static/data')
source = json.loads((out / 'teaser_spikes.json').read_text())
left, top, size = json.loads((out / 'dec-motion.json').read_text())['Tongue']['box']
# A fixed jittered grid avoids aliasing and flicker when the frame changes.
rng = np.random.default_rng(47)
y, x = np.mgrid[:size:2, :size:2].reshape(2, -1)
y, x = np.array([y, x]) + rng.integers(2, size=(2, len(x)))
# Subpixel sampling breaks up horizontal lines without changing frame alignment.
offset = rng.uniform(-.45, .45, (len(x), 2))
n = len(x)
blob = bytearray(n)
scale = 1 / 8192
rows = []
for trial in dict.fromkeys(f['trial'] for f in source['frames']):
    prefix = source['source_session'][:4]
    with np.load(Path(sys.argv[1]) / f'spikes_{prefix}_t{trial}.npz') as archive:
        poses = archive['pose'][:, 0]
        points = archive['xyz'].reshape(-1, 2, 320, 320, 3)[:, 0]
        images = archive['images'][:, 0]
        bins = archive['bins']
    for b, pose, xyz, image in zip(bins, poses, points, images):
        # Recenter the camera rays on the same crop as the recorded video.
        camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
        rays = camera / camera[..., 2:]
        center = rays[top + size//2, left + size//2]
        crop = np.s_[top:top+size, left:left+size]
        depth = camera[crop][..., 2]
        light = image[crop].astype(float)
        # Reject isolated depth spikes, excluding dark background from smoothing.
        mask = light > 78
        weight = gaussian_filter(mask.astype(float), 2.0)
        depth = gaussian_filter(median_filter(depth, 7) * mask, 2.0) / np.maximum(weight, .001)
        # The viewer's camera is 5.4 units from its pivot.
        d = depth[y, x] * (5.4 / .88)
        uv = rays[crop][y, x, :2] - center[:2]
        uv += offset * (rays[0, 1, 0] - rays[0, 0, 0])
        coords = np.column_stack((uv[:, 0]*d, -uv[:, 1]*d, 5.4-d))
        lum = np.where(mask[y, x], light[y, x]*.55, 0).astype('u1')
        coords[lum == 0] = 0
        blob.extend(bytes(-len(blob) % 2))
        rows.append(dict(trial=trial, bin=int(b), xyz_offset=len(blob), lum_offset=len(blob)+6*n))
        blob.extend(np.rint(coords/scale).clip(-32767,32767).astype('<i2').tobytes())
        blob.extend(lum.tobytes())
assert [(f['trial'], f['bin']) for f in rows] == [(f['trial'], f['bin']) for f in source['frames']]
focal = 1 / (rays[0, 1, 0] - rays[0, 0, 0])
meta = dict(session='dec-mouth', version=1, file=str(out/'dec-mouth.bin'), n_points=n,
            rig_start=n, wheel_start=n, scale=scale, zoom=round(float(focal)/(1.05*size), 4), frames=rows)
(out/'dec-mouth.bin').write_bytes(blob)
(out/'dec-mouth.json').write_text(json.dumps(meta))
