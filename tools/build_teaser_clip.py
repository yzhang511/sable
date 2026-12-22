"""Export one continuous, cleaned-up SABLE reconstruction clip for the teaser's 3D behavior panel.

The site's main cloud data (``tools/build_assets.py``) samples 10 pairs spread across the session,
so tweening between them morphs between unrelated poses. This script instead takes one run of
consecutive pairs (``RUN``), in which the mouse lifts and moves its front paw, and cleans it up:

- drops dark background pixels (dark in every frame of the run),
- drops "flying" pixels at depth edges (a pixel far from its image-grid neighbors in 3D in any
  frame), which otherwise smear between the animal and the background,
- drops isolated far-away outliers,
- smooths each kept pixel's position over time with a small kernel to remove frame-to-frame
  jitter, keeping the real motion.

It writes ``static/data/teaser_clip.json`` (one session entry in the same format as
``clouds.json``) and ``static/data/teaser_clip.bin``.

Run with an environment that has numpy and Pillow, e.g.::

    python tools/build_teaser_clip.py
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from build_assets import IMG_SIZE, INFER_ROOT, load_scene, viewing_frame

logger = logging.getLogger('build_teaser_clip')

SESSION = '4b00df29-3769-43be-bb40-128b1cba6d35'
RUN = list(range(2, 12))   # consecutive pairs: the front paw lifts and moves
PIXEL_STRIDE = 2           # must match the grid spacing cloud.js assumes for splat size
MIN_LUM = 22
EDGE_FACTOR = 4.5          # neighbor gap, relative to the median gap, that marks a flying pixel
RADIUS_PCT = 98.5          # drop points beyond this percentile of distance from the center
SMOOTH = np.array([0.25, 0.5, 0.25])


def flying_mask(points: np.ndarray) -> np.ndarray:
    """Flag pixels whose 3D gap to a strided grid neighbor is unusually large.

    Args:
        points: (2 * IMG_SIZE * IMG_SIZE, 3) per-pixel points of both views

    Returns:
        boolean mask over the same pixels, True where the pixel sits on a depth edge
    """
    n_pix, size, s = IMG_SIZE * IMG_SIZE, IMG_SIZE, PIXEL_STRIDE
    out = np.zeros(2 * n_pix, dtype=bool)
    for view in range(2):
        grid = points[view * n_pix:(view + 1) * n_pix].reshape(size, size, 3)
        gap = np.zeros((size, size))
        for dy, dx in ((0, s), (s, 0), (s, s), (s, -s)):
            # region of pixels p whose neighbor p + (dy, dx) is inside the image
            ya, xa = slice(0, size - dy), slice(max(0, -dx), size - max(0, dx))
            yb, xb = slice(dy, size), slice(max(0, dx), size - max(0, -dx))
            d = np.linalg.norm(grid[ya, xa] - grid[yb, xb], axis=2)
            gap[ya, xa] = np.maximum(gap[ya, xa], d)
            gap[yb, xb] = np.maximum(gap[yb, xb], d)
        out[view * n_pix:(view + 1) * n_pix] = (gap > EDGE_FACTOR * np.median(gap)).ravel()
    return out


def build(out_dir: Path, views: tuple[int, ...] = (0, 1)) -> dict:
    """Export the cleaned clip.

    Args:
        out_dir: site ``static`` directory
        views: which camera views' pixels to keep (0 left, 1 right)

    Returns:
        the session entry written to ``teaser_clip.json``
    """
    glbs = sorted((INFER_ROOT / 'glb' / SESSION).glob('*.glb'))
    if len(glbs) <= max(RUN):
        raise FileNotFoundError(f'expected > {max(RUN)} scenes for {SESSION}')
    scenes = [load_scene(glbs[idx]) for idx in RUN]

    n_pix = IMG_SIZE * IMG_SIZE
    yy, xx = np.meshgrid(
        np.arange(0, IMG_SIZE, PIXEL_STRIDE),
        np.arange(0, IMG_SIZE, PIXEL_STRIDE),
        indexing='ij',
    )
    grid_idx = (yy * IMG_SIZE + xx).ravel()
    idx_all = np.concatenate([grid_idx, grid_idx + n_pix])

    lum_max = np.max([s['lum'][idx_all] for s in scenes], axis=0)
    edge = np.any([flying_mask(s['points'])[idx_all] for s in scenes], axis=0)
    keep = (lum_max >= MIN_LUM) & ~edge & np.isin(idx_all // n_pix, views)
    logger.info(f'dark {np.sum(lum_max < MIN_LUM)}, edge {np.sum(edge)}, kept {np.sum(keep)}')

    ref = scenes[0]
    fg = ref['points'][idx_all[keep]][ref['lum'][idx_all[keep]] >= 40]
    rot, center, scale = viewing_frame(fg, ref['cams'])

    def to_view(x: np.ndarray) -> np.ndarray:
        return (x - center) @ rot.T * scale

    traj = np.stack([to_view(s['points'][idx_all]) for s in scenes])   # (T, N, 3)
    lum = np.stack([s['lum'][idx_all] for s in scenes])

    # isolated outliers: far from the center in any frame
    dist = np.linalg.norm(traj, axis=2).max(0)
    keep &= dist <= np.percentile(dist[keep], RADIUS_PCT)

    # temporal smoothing with edge replication
    padded = np.concatenate([traj[:1], traj, traj[-1:]])
    traj = sum(w * padded[k:k + len(scenes)] for k, w in enumerate(SMOOTH))

    idx_keep = np.flatnonzero(keep)
    traj, lum = traj[:, idx_keep], lum[:, idx_keep]
    view_id = (idx_all[idx_keep] >= n_pix).astype(np.uint8)
    bound = float(np.ceil(np.percentile(np.abs(traj), 99.9) * 10) / 10)
    quant = 32767.0 / bound

    blob = bytearray(view_id.tobytes())
    blob += b'\0' * (-len(blob) % 4)
    frames = []
    for pair, scene, pts, lm in zip(RUN, scenes, traj, lum):
        xyz = np.clip(np.round(pts * quant), -32767, 32767).astype('<i2')
        frames.append({
            'pair': pair,
            'xyz_offset': len(blob),
            'lum_offset': len(blob) + xyz.nbytes,
            'cams': np.round(to_view(scene['cams']), 4).tolist(),
        })
        blob += xyz.tobytes() + np.clip(lm, 0, 255).astype(np.uint8).tobytes()
        blob += b'\0' * (-len(blob) % 4)

    data_dir = out_dir / 'data'
    (data_dir / 'teaser_clip.bin').write_bytes(bytes(blob))
    entry = {
        'session': 'teaser-clip',
        'source_session': SESSION,
        'label': 'Mouse A',
        'file': 'static/data/teaser_clip.bin',
        'n_points': int(len(idx_keep)),
        'scale': bound / 32767.0,
        'frames': frames,
    }
    (data_dir / 'teaser_clip.json').write_text(json.dumps(entry, separators=(',', ':')))
    logger.info(f'wrote {len(idx_keep)} points x {len(RUN)} frames, {len(blob) / 1e6:.2f} MB')
    return entry


def main() -> None:
    """Parse arguments and build the clip."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--out', type=Path, default=Path(__file__).resolve().parent.parent / 'static',
        help='site static directory',
    )
    parser.add_argument(
        '--views', type=int, nargs='+', default=[0, 1], help='camera views to keep (0 left, 1 right)',
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    build(args.out, tuple(args.views))


if __name__ == '__main__':
    main()
