"""Build nose depth overlays from Cheese3D inference 20156493, B20 frame 3.

Run after build_teaser_trials.py with the GLB for
20231031_B20_chew_bl_000 frame 00000003 sample00.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

DATA = Path(__file__).resolve().parents[1] / 'static' / 'data'
# Center of the IBL nose and target depth of the tip, in viewer coordinates.
LANDMARKS = {'teaser_video': (.068, .216, .426), 'teaser_spikes': (.03, .252, .344)}


def left_cloud(path):
    """Read the first 320x320 camera grid from the packed Cheese3D point primitive."""
    blob = path.read_bytes()
    length = struct.unpack_from('<I', blob, 12)[0]
    scene = json.loads(blob[20:20+length])
    attributes = scene['meshes'][0]['primitives'][0]['attributes']

    def grid(key, dtype, channels):
        accessor = scene['accessors'][attributes[key]]
        buf = scene['bufferViews'][accessor['bufferView']]
        offset = 28 + length + buf.get('byteOffset', 0) + accessor.get('byteOffset', 0)
        return np.frombuffer(blob, dtype, 320*320*channels, offset).reshape(320, 320, channels)

    return grid('POSITION', '<f4', 3), grid('COLOR_0', 'u1', 4)[..., 0]


def smooth(value):
    t = np.clip(value, 0, 1)
    return t*t*(3-2*t)


def nose_profile(cloud):
    """Reflect the TL nose around its center and smooth the sampled depth."""
    points, intensity = cloud
    x, y, z = points.transpose(2, 0, 1)
    valid = ((intensity < 230) & (abs(x+1.4) < 9) & (abs(y+32) < 9)
             & (z > -103) & (z < -90))
    lateral = (x[valid]+1.4)*.016
    height = (y[valid]+32)*.016
    grid = (np.rint(np.r_[lateral, -lateral]*200+30).astype(int),
            np.rint(np.tile(height, 2)*200+30).astype(int))
    count, total = np.zeros((2, 61, 61))
    np.add.at(count, grid, 1)
    np.add.at(total, grid, np.tile(z[valid], 2))
    count = gaussian_filter(count, 3)
    surface = gaussian_filter(total, 3)/np.maximum(count, 1e-8)
    return (surface-surface[30, 30])*.016, count


def build(name, profile):
    meta = json.loads((DATA / f'{name}.json').read_text())
    blob = (DATA / f'{name}.bin').read_bytes()
    count = meta['rig_start']
    xyz = np.stack([np.frombuffer(blob, '<i2', 3*count, f['xyz_offset']).reshape(-1, 3)
                    for f in meta['frames']])
    cx, cy, tip = LANDMARKS[name]
    x, y, z = (xyz[0]*meta['scale']).T
    dx, dy = x-cx, y-cy
    radius = np.hypot(dx/.115, dy/.11)
    fixed = (xyz == xyz[0]).all((0, 2))
    ids = np.flatnonzero(fixed & (radius < 1) & (z > tip-.16))
    cells = [dx[ids]*200+30, dy[ids]*200+30]
    depth, weight = [map_coordinates(field, cells, order=1) for field in profile]
    # Raise only recessed samples and fade into the existing nose at the rim.
    blend = smooth((1-radius[ids])/.65)*smooth(weight/.1)
    new_z = z[ids]+blend*np.clip(tip+depth-z[ids], 0, .048)
    q = np.rint(new_z/meta['scale'])
    # Match the bridge to fur at the same height on both cheeks. Keep the
    # original white pad and fade the correction outward from the midline.
    bridge = fixed & (dy > .04) & (abs(dx) < .16) & (z > tip-.25)
    cheek = fixed & (abs(dx) > .16) & (abs(dx) < .245) & (z > -.04)
    light = np.median([np.frombuffer(blob, 'u1', count, f['lum_offset'])
                       for f in meta['frames']], axis=0)
    heights = np.arange(.04, .32, .02)
    levels = [np.median(light[cheek & (abs(dy-h) < .03)])
              if np.any(cheek & (abs(dy-h) < .03)) else np.nan for h in heights]
    known = np.isfinite(levels)
    target = np.interp(dy, heights[known], np.asarray(levels)[known])
    fade = smooth((dy-.04)/.055)*smooth((.16-abs(dx))/.075)
    reduction = np.where(bridge, .9*fade*np.maximum(light-target, 0), 0)
    depths = xyz[0, :, 2].copy()
    depths[ids] = q
    # Taper the two sides inward above the pad, with a small forward
    # curve through the center. The outer cheeks anchor the transition.
    upper = bridge * smooth((dy-.055)/.085) * smooth((z-tip+.25)/.10)
    taper = upper * smooth((.16-abs(dx))/.095)
    lateral = np.rint(-.38*dx*taper/meta['scale']).astype(int)
    lift = np.rint(.024*taper*np.exp(-(dx/.078)**2)/meta['scale']).astype(int)
    depths += lift.astype(depths.dtype)
    ids = np.union1d(ids, np.flatnonzero((reduction >= .5) | (taper > 0)))
    rows = np.column_stack((ids, depths[ids], lateral[ids]))
    if not len(rows) or rows.max() > 32767:
        raise ValueError('Invalid nose patch')
    header = struct.pack('<III', meta['version'], meta['n_points'], len(rows))
    (DATA / f'{name}_nose.bin').write_bytes(header+rows.astype('<i2').tobytes()
        + np.rint(reduction[ids]).astype('u1').tobytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    profile = nose_profile(left_cloud(parser.parse_args().glb))
    for name in LANDMARKS:
        build(name, profile)
