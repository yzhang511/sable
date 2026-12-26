"""Export the spike decoder's left-camera mouth, paw or body points before the static head rebuild.

Run from the site root with the directory of build_teaser_trials.py trial archives.
Pass --paws for the paw crop or --body to export the full mouse instead of the mouth.
"""
import json
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, median_filter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archives', type=Path)
group = parser.add_mutually_exclusive_group()
group.add_argument('--body', action='store_true')
group.add_argument('--paws', action='store_true')
args = parser.parse_args()
step = 2
if args.paws:
    region, name = 'Paws', 'dec-paws'
elif args.body:
    region, name = 'Body', 'dec-body'
else:
    region, name = 'Tongue', 'dec-mouth'
out = Path('static/data')
source = json.loads((out / 'teaser_spikes.json').read_text())
left, top, size = json.loads((out / 'dec-motion.json').read_text())[region]['box']
mouth = region == 'Tongue'
if mouth:
    # Extra cheek samples keep the edge of the cloud outside the angled view.
    left, top, size = 8, 22, 128
    yy, xx = np.mgrid[top:top+size, left:left+size]
    # Static spout silhouette in this session's left camera (320 px).
    tube = (yy >= 99) & (xx <= np.interp(yy, [99, 101, 106, 116, 122, 150],
                                                [40, 42, 45, 54, 54, 36]))
    # Fade sampling density from the lip into the underside of the jaw.
    lip_weight = np.exp(-((xx - 57) / 27)**2 - ((yy - 102) / 18)**2)
    lip = (lip_weight > .08) & ~tube
# A fixed jittered grid avoids aliasing and flicker when the frame changes.
rng = np.random.default_rng(47)
y, x = np.mgrid[:size:step, :size:step].reshape(2, -1)
y, x = np.array([y, x]) + rng.integers(step, size=(2, len(x)))
y, x = np.minimum([y, x], size - 1)
if mouth:
    # Keep every pixel around the mouth, where thin features span only a few samples.
    coarse_count = len(x)
    fine = lip.copy()
    fine[y, x] = False
    fy, fx = np.nonzero(fine)
    y, x = np.r_[y, fy], np.r_[x, fx]
    # Stable selection, independent of subpixel jitter and playback frame.
    threshold = rng.random(len(fx))
if args.body:
    # Exclude the support and head plate, retaining the muzzle, spout and wheel.
    area = Image.new('L', (size, size))
    ImageDraw.Draw(area).polygon([(0, 0), (164, 0), (164, 20), (205, 32),
                                 (210, 58), (256, 62), (254, 146), (295, 320),
                                 (42, 320), (42, 225), (0, 225)], fill=1)
    # Keep fine samples around the eye and sparser ones on the wheel.
    keep = np.asarray(area)[y, x].astype(bool) & ((y < 226) | (rng.random(len(y)) < .35))
    y, x = y[keep], x[keep]
    # Taper density gradually around the eye to avoid a rectangular seam.
    candidates = np.ones((size, size), bool)
    candidates[y, x] = False
    ey, ex = np.nonzero(candidates)
    distance = ((ex - 102) / 18) ** 2 + ((ey - 25) / 15) ** 2
    extra = rng.random(len(ey)) < .88 * np.exp(-distance)
    y, x = np.r_[y, ey[extra]], np.r_[x, ex[extra]]
# Subpixel sampling breaks up horizontal lines without changing frame alignment.
offset = rng.uniform(-.45, .45, (len(x), 2))
n = len(x)
blob = bytearray(n)
scale = 1 / 8192
rows = []
for trial in dict.fromkeys(f['trial'] for f in source['frames']):
    prefix = source['source_session'][:4]
    with np.load(args.archives / f'spikes_{prefix}_t{trial}.npz') as archive:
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
        mask = light > (28 if args.body or args.paws else 78)
        depth = median_filter(depth, 7)
        if mouth:
            # Exclude background depth jumps before estimating surface normals.
            mask = (light > 56) & ~tube & (depth > .74) & (depth < 1.03)
        sigma = 3 if mouth else 2
        weight = gaussian_filter(mask.astype(float), sigma)
        depth = gaussian_filter(depth * mask, sigma) / np.maximum(weight, .001)
        if mouth:
            # A soft upper-left light reveals curvature even on saturated fur.
            dy, dx = np.gradient(depth)
            slope = (rays[0, 1, 0] - rays[0, 0, 0]) * depth
            normal = np.stack((dx, dy, slope), axis=-1)
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
            diffuse = np.clip(normal @ [-.58, -.52, .62], 0, 1)
            light = light * (.43 + .75 * diffuse)
            mask &= weight > .28
            # Extend the foreground depth across thin, visible features only.
            # Reject isolated background noise and all samples inside the spout.
            distance, nearest = distance_transform_edt(~mask, return_indices=True)
            edge = lip & ~mask & (image[crop] >= 46) & (distance <= 8)
            depth[edge] = depth[tuple(nearest[:, edge])]
            light[edge] = image[crop][edge] * (.85 - .04 * distance[edge])
            mask |= edge
            # Keep only the connected muzzle, excluding detached spout reflections.
            groups, count = label(mask)
            if count:
                mask = groups == (1 + np.bincount(groups.ravel())[1:].argmax())
            emphasis = lip_weight * (.48 + .52 * np.clip(1 - weight, 0, 1))
            # Soften changes in shading across the transition to inferred depth.
            light = .75 * light + .25 * image[crop] + 34 * emphasis
        # The viewer's camera is 5.4 units from its pivot.
        d = depth[y, x] * (5.4 / .88)
        uv = rays[crop][y, x, :2] - center[:2]
        # The paw crop center lies between the two middle pixel centers.
        uv += (offset + (.5 if args.paws else 0)) * (rays[0, 1, 0] - rays[0, 0, 0])
        coords = np.column_stack((uv[:, 0]*d, -uv[:, 1]*d, 5.4-d))
        if args.paws:
            # Enhance local contrast using only this decoded frame.
            light = np.clip(light + .75 * (light - gaussian_filter(light, 10)), 0, 255)
        lum = np.where(mask[y, x], np.maximum(16, light[y, x]*.55), 0).astype('u1')
        if mouth:
            extra = np.arange(coarse_count, n)
            retain = emphasis[y[extra], x[extra]]
            lum[extra[threshold > retain]] = 0
        coords[lum == 0] = 0
        blob.extend(bytes(-len(blob) % 2))
        rows.append(dict(trial=trial, bin=int(b), xyz_offset=len(blob), lum_offset=len(blob)+6*n))
        blob.extend(np.rint(coords/scale).clip(-32767,32767).astype('<i2').tobytes())
        blob.extend(lum.tobytes())
assert [(f['trial'], f['bin']) for f in rows] == [(f['trial'], f['bin']) for f in source['frames']]
focal = 1 / (rays[0, 1, 0] - rays[0, 0, 0])
meta = dict(session=name, version=4 if mouth else 1, file=str(out/f'{name}.bin'), n_points=n,
            rig_start=n, wheel_start=n, scale=scale, zoom=round(float(focal)/(1.05*size), 4), frames=rows)
(out/f'{name}.bin').write_bytes(blob)
(out/f'{name}.json').write_text(json.dumps(meta))
