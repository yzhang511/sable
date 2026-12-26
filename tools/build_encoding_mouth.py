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
# A fixed jittered grid avoids aliasing and flicker when the frame changes.
rng = np.random.default_rng(47)
y, x = np.mgrid[:size:1, :size:1].reshape(2, -1)
# Subpixel sampling breaks up horizontal lines without changing frame alignment.
offset = rng.uniform(-.38, .38, (len(x), 2))
# Use the same subset throughout playback to avoid shimmering.
keep = rng.random(len(x)) < .65
n = len(x)
blob = bytearray(n)
scale = 1 / 4096
rows = []
# Register each trial to the same crop.
uv = (np.column_stack((x, y)) + offset + .5 - [38, 62]) / 76
u, v = np.meshgrid(np.arange(size)+left, np.arange(size)+top)
tube = (v >= 123) & (u <= np.minimum(72, v - 56))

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
        crop = np.s_[top:top+size, left:left+size]
        depth = camera[crop][..., 2]
        light = image[crop].astype(float)
        # Reject isolated depth spikes, excluding dark background from smoothing.
        mask = (light > 29) & ~tube
        weight = gaussian_filter(mask.astype(float), 2.0)
        depth = gaussian_filter(median_filter(depth, 7) * mask, 2.0) / np.maximum(weight, .001)
        # The viewer's camera is 5.4 units from its pivot.
        # Register depth against the cheek, limiting silhouette outliers.
        cheek = depth[36:52, 40:60]
        reference = np.median(cheek[cheek > 0])
        z = 1.35 * np.tanh(9 * (reference - depth[y, x]) / reference)
        d = 5.4 - z
        coords = np.column_stack((uv[:, 0]*d, -uv[:, 1]*d, 5.4-d))
        lum = np.where(mask[y, x], np.maximum(16, light[y, x]*.70), 0).astype('u1')
        # Preserve thin strands and the lick tip at their native density.
        fine = ((v[y,x] >= 98) & (u[y,x] < 55)) | ((v[y,x] >= 125) & (u[y,x] <= 81))
        lum[~(keep | fine)] = 0
        visible = lum > 0
        lum[visible] = np.clip(lum[visible].astype(float) + 30*z[visible] + 14, 16, 150)
        coords[~visible] = 0
        # Follow the snout edge and select only visible strands outside it.
        edge = np.argmax(mask[38:48], axis=1)
        nx = int(np.median(edge)) + 4
        ny = int(np.argmin(np.convolve(edge, np.ones(3), mode='valid'))) + 39
        nose = (x-nx)**2 + (y-ny)**2 < 36
        hairs = (x+left >= 33) & (x+left <= 54) & (y+top >= 98) & (y+top <= 114)
        hairs &= x+left < 46 + .75*(y+top-98)
        face = {name: np.flatnonzero(region & (lum > 0)).tolist()
                for name, region in [('nose', nose), ('whiskers', hairs)]}
        if len(rows) in extensions:
            outline = Image.new('L', (size, size))
            ImageDraw.Draw(outline).polygon([(u-left, v-top) for u,v in extensions[len(rows)]], fill=1)
            face['tongue'] = np.flatnonzero(np.asarray(outline)[y,x] & (lum > 0)).tolist()
        blob.extend(bytes(-len(blob) % 2))
        rows.append(dict(face=face, trial=trial, bin=int(b), xyz_offset=len(blob), lum_offset=len(blob)+6*n))
        blob.extend(np.rint(coords/scale).clip(-32767,32767).astype('<i2').tobytes())
        blob.extend(lum.tobytes())
assert [(f['trial'], f['bin']) for f in rows] == [(f['trial'], f['bin']) for f in source['frames']]
meta = dict(session='enc-mouth', version=9, file=str(out/'enc-mouth.bin'), n_points=n,
            rig_start=n, wheel_start=n, scale=scale, zoom=1.15, frames=rows)
(out/'enc-mouth.bin').write_bytes(blob)
(out/'enc-mouth.json').write_text(json.dumps(meta))
