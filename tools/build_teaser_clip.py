"""Build the upper-left teaser view from the same SABLE scenes as Explore.

Keep full sampling in the left camera's image grid. The head is fixed in
this recording, so use robust temporal estimates there and preserve the
individual paw poses. The crop is specific to Mouse A and this run.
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



def build(out_dir: Path) -> dict:
    """Export a stabilized left-camera point cloud for each consecutive pair."""
    glbs = sorted((INFER_ROOT / 'glb' / SESSION).glob('*.glb'))
    scenes = [load_scene(glbs[idx]) for idx in RUN]
    y, x = np.indices((IMG_SIZE, IMG_SIZE))
    # Keep the head plate for context, excluding the support and water tube.
    mask = ((x > 37) & (x < 243) & (y > 20) & (y < 235)
            & ((y < 123) | (x > 73) | (y > 174) & (x > 59)))
    idx_keep = np.flatnonzero(mask)
    view_id = np.zeros(len(idx_keep), dtype=np.uint8)
    # Left camera looks along +X. Recenter each scene on the fixed cheek.
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    anchor = np.flatnonzero((x > 92) & (x < 164) & (y > 65) & (y < 114))
    centers = [np.median(s['points'][anchor], axis=0) for s in scenes]

    def to_view(points, center):
        return (points - center) @ rot.T * 3.0 - [0.12, -0.23, -0.18]

    def regularize(scene, center):
        # Average foreground depths along neighboring camera rays. Background
        # estimates at the silhouette otherwise stretch into long streaks.
        apex = scene['cams'][0, 0]
        points = scene['points'][:IMG_SIZE ** 2].reshape(IMG_SIZE, IMG_SIZE, 3)
        depth = points[:, :, 0] - apex[0]
        bright = scene['lum'][:IMG_SIZE ** 2].reshape(x.shape) > 19
        valid = bright & mask & (depth < 1.19) & (depth > 0.79)

        def average(radius):
            weight = gaussian_filter(valid.astype(float), radius)
            return gaussian_filter(depth * valid, radius) / np.maximum(weight, 1e-6), weight

        local, support = average(4)
        wide, _ = average(14)
        blend = np.clip(support * 4, 0, 1)
        filtered = np.clip(local * blend + wide * (1 - blend), 0.84, 1.19)
        rays = (points - apex) / depth[:, :, None]
        # Fit the pinhole grid to reliable rays to suppress lateral outliers.
        grid = np.stack([x, y, np.ones_like(x)], axis=-1)
        camera = np.linalg.lstsq(grid[valid], rays[valid], rcond=None)[0]
        rays = grid @ camera
        corrected = apex + rays * filtered[:, :, None]
        return to_view(corrected.reshape(-1, 3)[idx_keep], center)

    traj = np.stack([regularize(s, c) for s, c in zip(scenes, centers)])
    lum = np.stack([s['lum'][idx_keep] for s in scenes])
    motion = np.clip((y.ravel()[idx_keep] - 100) / 48, 0, 1)
    motion = motion * motion * (3 - 2 * motion)
    padded = np.pad(traj, ((1, 1), (0, 0), (0, 0)), mode='edge')
    smooth = (padded[:-2] + 2 * traj + padded[2:]) / 4
    fixed = np.median(traj, axis=0)
    traj = fixed + motion[:, None] * (smooth - fixed)
    lum = lum * motion + np.median(lum, axis=0) * (1 - motion)
    lum = np.where(lum < 14, 0, 240 * (lum / 255) ** 0.72)
    keep = (lum.max(axis=0) > 0) & (np.linalg.norm(traj, axis=2).min(axis=0) < 1.35)
    traj, lum, view_id = traj[:, keep], lum[:, keep], view_id[keep]
    bound = float(np.ceil(np.percentile(np.abs(traj), 99.9) * 10) / 10)
    quant = 32767.0 / bound

    blob = bytearray(view_id.tobytes())
    blob += b'\0' * (-len(blob) % 4)
    frames = []
    for pair, scene, center, pts, lm in zip(RUN, scenes, centers, traj, lum):
        xyz = np.clip(np.round(pts * quant), -32767, 32767).astype('<i2')
        frames.append({
            'pair': pair,
            'xyz_offset': len(blob),
            'lum_offset': len(blob) + xyz.nbytes,
            'cams': np.round(to_view(scene['cams'], center), 4).tolist(),
        })
        blob += xyz.tobytes() + np.clip(lm, 0, 255).astype(np.uint8).tobytes()
        blob += b'\0' * (-len(blob) % 4)

    data_dir = out_dir / 'data'
    (data_dir / 'teaser_clip.bin').write_bytes(bytes(blob))
    entry = {
        'session': 'teaser-clip', 'version': 3,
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
