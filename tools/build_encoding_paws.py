"""Build the two encoding paw close-ups from the Mouse A trial archive directory."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

out = Path('static/data')
meta = json.loads((out / 'teaser_video.json').read_text())
trials = list(dict.fromkeys(f['trial'] for f in meta['frames']))
archives = [np.load(Path(sys.argv[1]) / f'video_4b00_t{t}.npz') for t in trials]
assert [(t, int(b)) for t, a in zip(trials, archives) for b in a['bins']] == [
    (f['trial'], f['bin']) for f in meta['frames']]
images, poses, xyz = [np.concatenate([a[k] for a in archives]) for k in ('images', 'pose', 'xyz')]
xyz = xyz.reshape(len(images), 2, 320, 320, 3)


def recorded_frame(task):
    trial, b, camera = task
    directory = Path('/work/hdd/bfsr/xdai3/IBL_data/synchronized/extracted_frames/eval')
    session = meta['source_session']
    folder = directory / f'{camera}Camera.video' / f'_iblrig_{camera}Camera.downsampled.{session}'
    with Image.open(folder / 'test' / f'interval{trial}timebin{b}.png') as im:
        return np.array(im.convert('L').resize((320, 320)))


# Three actual exposures per depth frame, with no mixing across trials.
tasks = [(f['trial'], f['bin'] + b, camera) for f in meta['frames']
         for b in (0, 2, 4) for camera in ('left', 'right')]
with ThreadPoolExecutor(6) as pool:
    recorded = np.stack(list(pool.map(recorded_frame, tasks))).reshape(len(images), 3, 2, 320, 320)
assert np.array_equal(recorded[:, 0], images)


def export(side, name, cx, cy, height):
    # A camera-aligned window avoids overlap between the two reconstructions.
    # Keep the complete reach of the fingers, excluding the post and spout.
    rows, cols = np.mgrid[cy-height//2:cy+height//2, cx-112:cx+112]
    if side == 0:
        inside = (cols < 246) & (cols > np.interp(rows, [98, 150, 185, 215], [87, 68, 59, 76]))
        near = cols > 105
    else:
        inside = (cols > np.interp(rows, [114, 210, 308], [47, 51, 54])) & (cols < np.interp(rows, [90, 138, 165, 205, 245], [265, 272, 258, 270, 281]))
        near = cols < 180
    rng = np.random.default_rng(35)
    light = recorded[:, :, side][:, :, rows, cols].astype(float)
    # Sample the toes at pixel resolution, with progressively fewer samples in the fur.
    dense = (light.max((0, 1)) > 94) & (rows > 142)
    density = np.where(dense, .92, np.where(light.max((0, 1)) > 25, .36, .16))
    y, x = np.where(inside & (rng.random(cols.shape) < density))
    u, v = cols[y, x], rows[y, x]
    n = len(x)
    offset = rng.uniform(-.35, .35, (n, 2))
    uv = (np.column_stack((u-cx, cy-v)) + offset) / height
    # All frames share camera rays. Pack them once, then store depth, tone
    # and the visible paw ID per frame instead of repeating XYZ coordinates.
    blob = bytearray(np.rint(uv * 16384).astype('<i2').tobytes())
    frames = []
    for k, stamp in enumerate(meta['frames']):
        pose = poses[k, side]
        depth = (xyz[k, side, rows, cols] - pose[:3, 3]) @ pose[:3, 2]
        depth = median_filter(depth, 7)
        # Spatially denoise each surface separately at the paw/wheel boundary.
        image = light[k, 0]
        bright = (image > 65) & (rows > 133)
        valid = (image > 8) & inside
        _, groups, stats, _ = cv2.connectedComponentsWithStats(valid.astype('u1'))
        valid &= stats[groups, cv2.CC_STAT_AREA] > 35
        smooth = depth.copy()
        for surface in (valid & bright, valid & ~bright):
            weights = gaussian_filter(surface.astype(float), 2)
            values = gaussian_filter(depth * surface, 2)
            smooth[surface] = values[surface] / weights[surface]
        reference = np.median(smooth[valid & (rows < cy-20)])
        z = .67 * np.tanh(6 * (reference - smooth[y, x]) / reference)
        frames.append(dict(trial=stamp['trial'], bin=stamp['bin'], offset=len(blob)))
        # Signed 8-bit depth, six bits of brightness and two bits of paw ID.
        blob.extend(np.rint(z * 180).astype('i1').tobytes())
        for image in light[k]:
            _, groups, stats, _ = cv2.connectedComponentsWithStats(((image > 8) & inside).astype('u1'))
            valid = (groups != 0) & (stats[groups, cv2.CC_STAT_AREA] > 35)
            # Identify bright connected forepaws per frame. For the right camera
            # the near foot reaches down past the far foot, even when they cross.
            skin = (image > 80) & valid & (rows > (159 if side == 0 else 179))
            _, groups, stats, centers = cv2.connectedComponentsWithStats(skin.astype('u1'))
            foot = near.copy()
            for group, (gx, gy, w, h, area) in enumerate(stats[1:], 1):
                if area < 18:
                    skin[groups == group] = False
                    continue
                center_x = centers[group, 0] + cols.min()
                if side:
                    foot[groups == group] = gy + h + rows.min() > 248 or center_x < 166
                elif w < 55:
                    # In these two frames the near paw crosses in front of the other.
                    crossed = stamp['trial'] in (7, 36) and stamp['bin'] == 48
                    foot[groups == group] = center_x > 105 or (crossed and center_x > 85)
            # Fall back to camera position when the two paws merge during a lift.
            if not np.any(skin & foot):
                foot = near
            labels = np.where(skin[y, x], np.where(foot[y, x], side+1, 2-side), 0)
            gray = image + .4 * (image - gaussian_filter(image, 3))
            lum = 240 * (1 - np.exp(-np.maximum(gray[y, x], 0) / 90)) + 14
            lum[~valid[y, x]] = 0
            blob.extend((np.rint(lum / 4).clip(0, 63).astype('u1') | (labels << 6).astype('u1')).tobytes())
    description = dict(session=name, source_session=meta['source_session'], version=1,
                       file=str(out/f'{name}.bin'), n_points=n, rig_start=n, wheel_start=n,
                       scale=1/4096, frames=frames)
    (out/f'{name}.bin').write_bytes(blob)
    (out/f'{name}.json').write_text(json.dumps(description, separators=(',', ':')))
    print(name, n, len(blob))


export(0, 'enc-left-paw', 148, 177, 152)
export(1, 'enc-right-paw', 168, 211, 194)
