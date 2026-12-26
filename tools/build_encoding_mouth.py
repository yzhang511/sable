"""Export Mouse A's left-camera mouth points before the static head rebuild.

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
left, top, size = 21, 72, 76
# Visible extensions toward the spout, traced in the 320px left camera.
# Stop at the lip and exclude the reflective metal tip.
extensions = {
    1: [(67,117),(74,118),(79,127),(79,136),(76,139),(73,139),(73,133),(66,124)],
    3: [(65,115),(74,117),(74,125),(66,125),(64,122)],
    17: [(70,119),(75,119),(77,127),(73,127),(70,125)],
    29: [(64,117),(72,117),(74,127),(69,126),(64,123)],
    37: [(64,116),(72,117),(73,125),(67,125),(64,123)],
}
# A fixed jittered grid avoids aliasing and flicker when the frame changes.
rng = np.random.default_rng(47)
y, x = np.mgrid[:size:1, :size:1].reshape(2, -1)
# Subpixel sampling breaks up horizontal lines without changing frame alignment.
offset = rng.uniform(-.25, .25, (len(x), 2))
n = len(x)
blob = bytearray(n)
scale = 1 / 8192
rows = []
for trial in dict.fromkeys(f['trial'] for f in source['frames']):
    prefix = source['source_session'][:4]
    with np.load(Path(sys.argv[1]) / f'video_{prefix}_t{trial}.npz') as archive:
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
        mask = light > 29
        weight = gaussian_filter(mask.astype(float), 2.0)
        depth = gaussian_filter(median_filter(depth, 7) * mask, 2.0) / np.maximum(weight, .001)
        # The viewer's camera is 5.4 units from its pivot.
        d = depth[y, x] * (5.4 / .88)
        uv = rays[crop][y, x, :2] - center[:2]
        uv += offset * (rays[0, 1, 0] - rays[0, 0, 0])
        coords = np.column_stack((uv[:, 0]*d, -uv[:, 1]*d, 5.4-d))
        lum = np.where(mask[y, x], np.maximum(16, light[y, x]*.70), 0).astype('u1')
        coords[lum == 0] = 0
        # Follow the leading edge of the muzzle. The whisker pad is a
        # regional proxy because individual hairs are below crop resolution.
        edge = np.argmax(mask[14:24], axis=1)
        nx = int(np.median(edge)) + 4
        ny = int(np.argmin(np.convolve(edge, np.ones(3), mode='valid'))) + 15
        face = {}
        for name, cx, cy, rx, ry in [('nose', nx, ny, 6, 6),
                                     ('whiskers', nx+15, ny+5, 10, 8)]:
            region = ((x-cx)/rx)**2 + ((y-cy)/ry)**2 < 1
            face[name] = np.flatnonzero(region & (lum > 0)).tolist()
        # Include visible fine whiskers below the nose, above the spout.
        hairs = (x+left >= 33) & (x+left <= 54) & (y+top >= 98) & (y+top <= 114)
        face['whiskers'].extend(np.flatnonzero(hairs & (lum > 0)).tolist())
        if len(rows) in extensions:
            outline = Image.new('L', (size, size))
            ImageDraw.Draw(outline).polygon([(u-left, v-top) for u,v in extensions[len(rows)]], fill=1)
            face['tongue'] = np.flatnonzero(np.asarray(outline)[y,x] & (lum > 0)).tolist()
        blob.extend(bytes(-len(blob) % 2))
        rows.append(dict(face=face, trial=trial, bin=int(b), xyz_offset=len(blob), lum_offset=len(blob)+6*n))
        blob.extend(np.rint(coords/scale).clip(-32767,32767).astype('<i2').tobytes())
        blob.extend(lum.tobytes())
assert [(f['trial'], f['bin']) for f in rows] == [(f['trial'], f['bin']) for f in source['frames']]
focal = 1 / (rays[0, 1, 0] - rays[0, 0, 0])
meta = dict(session='enc-mouth', version=3, file=str(out/'enc-mouth.bin'), n_points=n,
            rig_start=n, wheel_start=n, scale=scale, zoom=round(float(focal)/(1.05*size), 4), frames=rows)
(out/'enc-mouth.bin').write_bytes(blob)
(out/'enc-mouth.json').write_text(json.dumps(meta))
