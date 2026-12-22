"""Build a stabilized two-camera orbit for Mouse A's head-fixed clip.

The masks, depth ranges and corresponding landmarks are calibrated for
these ten pairs only. This display asset is not used in Explore or evaluation.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from build_assets import IMG_SIZE, INFER_ROOT, load_scene

logger = logging.getLogger('build_teaser_clip')

SESSION = '4b00df29-3769-43be-bb40-128b1cba6d35'
RUN = list(range(2, 12))   # consecutive pairs: the front paw lifts and moves



def surface(scenes, side):
    """Register one camera surface in a common nose-centered coordinate system."""
    y, x = np.indices((IMG_SIZE, IMG_SIZE))
    # Express both camera grids in left-profile pixels using nose, eye and paw landmarks.
    u = (319 - x - 24) * 1.06 + 43 if side else x
    v = (y - 98) * 0.90 + 89 if side else y
    mask = ((u >= 42) & (u < 243) & (v > 27) & (v < 233)
            & ((v < 122) | (u > 73) | ((v > 171) & (u > 61))))
    idx = np.flatnonzero(mask)
    points = np.stack([s['points'].reshape(2, IMG_SIZE, IMG_SIZE, 3)[side] for s in scenes])
    light = np.stack([s['lum'].reshape(2, IMG_SIZE, IMG_SIZE)[side] for s in scenes])
    # The raw scene axes point into the left (+X) and right (+Z) cameras' fields.
    depth = points[..., 2 if side else 0]
    cheek = (abs(u - 105) < 16) & (abs(v - 86) < 14)
    depth = depth - np.median(depth[:, cheek], axis=1)[:, None, None]
    valid = mask & (light > 17) & (depth > -0.09) & (depth < 0.24)
    weights = gaussian_filter(valid.astype(float), (0, 6, 6))
    filtered = gaussian_filter(depth * valid, (0, 6, 6)) / np.maximum(weights, 1e-6)
    # Lock the face, including the chin. Only the lower torso and paws move.
    motion = np.clip((v.ravel()[idx] - 133) / 32, 0, 1)
    motion = motion * motion * (3 - 2 * motion)
    lum = light.reshape(len(scenes), -1)[:, idx]
    lum = lum * motion + np.median(lum, axis=0) * (1 - motion)
    lum = np.where(lum < 12, 0, 240 * (lum / 255) ** 0.72)
    d = filtered.reshape(len(scenes), -1)[:, idx]
    fixed = np.median(d, axis=0)
    smooth = gaussian_filter(d, (0.85, 0))
    d = fixed + motion * (smooth - fixed)
    a, b = u.ravel()[idx], v.ravel()[idx]
    # Register each horizontal scanline to the midline of the muzzle.
    # The two oblique camera grids overlap here; avoid crossing the surfaces.
    edge = np.interp(b, [27, 40, 60, 80, 90, 110, 122, 135, 148],
                     [87, 81, 64, 46, 43, 56, 77, 95, 103])
    face = np.clip((151 - b) / 20, 0, 1)
    lum[:, (a < edge - 2) & (b < 132)] = 0
    # Sample just inside the silhouette to avoid a dark background seam.
    for row in np.unique(b[b < 132]):
        line = np.flatnonzero((b == row) & (a >= edge - 2))
        line = line[np.argsort(a[line])]
        lum[:, line[:10]] = np.median(lum[:, line[10:16]], axis=1)[:, None]
    along = (a - 43) * 0.0019
    # Limit low-confidence depths at occlusions using the profile envelope.
    width = np.interp(a, [43, 80, 115, 150, 185, 225, 243],
                      [0.033, 0.073, 0.097, 0.112, 0.129, 0.12, 0.105])
    taper = np.tanh(np.maximum(a - edge - 1, 0) / 26)
    measured = (along - d) / np.sqrt(2)
    lateral = width + 0.15 * np.clip(measured - width, -0.045, 0.045)
    lateral *= 1 - face * (1 - taper)
    forward = along * 0.85 + 0.17 * lateral
    traj = np.empty((*d.shape, 3))
    traj[..., 0] = lateral * (1 if side else -1)
    traj[..., 1] = (130 - b) * 0.0019
    traj[..., 2] = 0.173 - forward
    # Use one fixed spatial sample so points never sparkle between frames.
    rng = np.random.default_rng(42 + side)
    keep = (lum.max(axis=0) > 0) & (b < 139) & (rng.random(len(a)) < 0.079)
    # Trim the fixation bar and the straight rear edge of the image crop.
    keep &= (b > np.interp(a, [75, 98, 120, 155, 215, 243], [49, 36, 34, 60, 65, 85]))
    keep &= a < np.interp(b, [70, 95, 140], [216, 240, 227])
    # Preserve the eye as negative space when removing camera intensity.
    keep &= ((a - 115) / 12) ** 2 + ((b - 61) / 10) ** 2 > 1
    profile = traj[:, keep] * 3.5
    body = fit_body(side)
    cloud = np.concatenate([profile, body], axis=1)
    return cloud, np.full(cloud.shape[:2], 255, dtype=np.uint8), np.full(cloud.shape[1], side, dtype=np.uint8)


def shell(n):
    """Evenly sampled unit sphere, with persistent indices for interpolation."""
    i = np.arange(n)
    y = 1 - (2 * i + 1) / n
    r = np.sqrt(1 - y * y)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), y, r * np.sin(phi)], axis=1)


def fit_body(side):
    """Approximate occluded volume from the outline and near-paw landmarks."""
    # Palm centers measured in each 320px camera frame, in RUN order.
    palms = [
        [(115,166), (113,166), (124,168), (129,173), (130,174),
         (129,182), (129,187), (128,188), (126,190), (125,191)],
        [(131,251), (131,251), (124,251), (132,249), (137,241),
         (140,234), (145,236), (147,240), (151,242), (150,248)],
    ]
    sign = 1 if side else -1
    chest = shell(2100) * [0.395, 0.31, 0.422] + [0, 0.038, -0.22]
    chest = chest[(chest[:, 0] * sign > 0) & (chest[:, 1] < 0.03)]
    # Close the crown beneath the occluding head plate.
    crown = shell(600) * [0.295, 0.22, 0.30] + [0, 0.391, 0.19]
    crown = crown[(crown[:, 0] * sign > 0) & (crown[:, 1] > 0.41)]
    # Bridge the sparsely sampled midline of the muzzle.
    muzzle = shell(800) * [0.20, 0.205, 0.225] + [0, 0.245, 0.364]
    muzzle = muzzle[(muzzle[:, 0] * sign > 0) & (muzzle[:, 2] > 0.415)]
    frames = []
    for col, row in palms[side]:
        u, v = ((295 - col) * 1.06 + 43, (row - 98) * 0.9 + 89) if side else (col, row)
        palm = np.array([sign * 0.254, (130 - v) * 0.00665, 0.60 - (u - 43) * 0.00565])
        shoulder = np.array([sign * 0.292, -0.062, -0.24])
        axis = palm - shoulder
        length = np.linalg.norm(axis)
        axis /= length
        across = np.cross(axis, [0, 0, 1])
        across /= np.linalg.norm(across)
        basis = np.stack([across, np.cross(axis, across), axis])
        arm = shell(245)
        radius = 0.117 - 0.042 * arm[:, 2:3]
        arm[:, :2] *= radius
        arm[:, 2] *= length / 2 + 0.035
        arm = arm @ basis + (shoulder + palm) / 2
        hand = shell(74) * [0.077, 0.048, 0.071] + palm
        toes = []
        for j in range(-1, 3):
            offset = j - 0.5
            toe = shell(15) * [0.013, 0.039, 0.016]
            toe[:, 2] -= toe[:, 1] * 0.7
            toes.append(toe + palm + [offset * 0.035, -0.048, 0.058 - abs(offset) * 0.009])
        frames.append(np.vstack([chest, crown, muzzle, arm, hand, *toes]))
    return np.array(frames)


def build(out_dir: Path) -> dict:
    """Export both surfaces with shared point indices across time."""
    glbs = sorted((INFER_ROOT / 'glb' / SESSION).glob('*.glb'))
    scenes = [load_scene(glbs[idx]) for idx in RUN]
    left, right = [surface(scenes, side) for side in range(2)]
    traj = np.concatenate([left[0], right[0]], axis=1)
    lum = np.concatenate([left[1], right[1]], axis=1)
    view_id = np.concatenate([left[2], right[2]])
    bound = float(np.ceil(np.percentile(np.abs(traj), 99.9) * 10) / 10)
    quant = 32767.0 / bound

    blob = bytearray(view_id.tobytes())
    blob += b'\0' * (-len(blob) % 4)
    frames = []
    for pair, pts, lm in zip(RUN, traj, lum):
        xyz = np.clip(np.round(pts * quant), -32767, 32767).astype('<i2')
        frames.append({
            'pair': pair,
            'xyz_offset': len(blob),
            'lum_offset': len(blob) + xyz.nbytes,
            'cams': [],
        })
        blob += xyz.tobytes() + np.clip(lm, 0, 255).astype(np.uint8).tobytes()
        blob += b'\0' * (-len(blob) % 4)

    data_dir = out_dir / 'data'
    (data_dir / 'teaser_clip.bin').write_bytes(bytes(blob))
    entry = {
        'session': 'teaser-clip', 'version': 5,
        'source_session': SESSION,
        'label': 'Mouse A',
        'file': 'static/data/teaser_clip.bin',
        'n_points': len(view_id),
        'scale': bound / 32767.0,
        'frames': frames,
    }
    (data_dir / 'teaser_clip.json').write_text(json.dumps(entry, separators=(',', ':')))
    logger.info(f'wrote {len(view_id)} points x {len(RUN)} frames, {len(blob) / 1e6:.2f} MB')
    return entry


def main() -> None:
    """Parse arguments and build the clip."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--out', type=Path, default=Path(__file__).resolve().parent.parent / 'static',
        help='site static directory',
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    build(args.out)


if __name__ == '__main__':
    main()
