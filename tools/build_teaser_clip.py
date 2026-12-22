"""Downsample consecutive Mouse A reconstructions from the original Explore GLBs."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from build_assets import IMG_SIZE, INFER_ROOT, MIN_LUM, PIXEL_STRIDE, load_scene, viewing_frame

logger = logging.getLogger('build_teaser_clip')

SESSION = '4b00df29-3769-43be-bb40-128b1cba6d35'
RUN = list(range(2, 12))   # consecutive pairs: the front paw lifts and moves



def align_clip(traj, lum, view_id, rows):
    """Remove camera drift using the fixed head, without fitting anatomy."""
    ref = len(traj) // 2
    head = rows < np.where(view_id == 0, 131, 145)
    for side in (0, 1):
        camera = view_id == side
        for frame in range(len(traj)):
            if frame == ref:
                continue
            valid = (head & camera & (lum[frame] >= MIN_LUM) & (lum[ref] >= MIN_LUM))
            src, dst = traj[frame, valid], traj[ref, valid]
            # Trim unreliable edges and solve for a rigid transform only.
            keep = np.ones(len(src), dtype=bool)
            for _ in range(3):
                a, b = src[keep].mean(0), dst[keep].mean(0)
                u, _, vt = np.linalg.svd((src[keep] - a).T @ (dst[keep] - b))
                if np.linalg.det(u @ vt) < 0:
                    u[:, -1] *= -1
                rotation = u @ vt
                residual = np.linalg.norm((src - a) @ rotation + b - dst, axis=1)
                keep = residual <= np.quantile(residual, 0.75)
            traj[frame, camera] = (traj[frame, camera] - a) @ rotation + b

    # This mouse is head-fixed. Reuse actual reference samples above the
    # forelegs so reconstruction noise cannot animate the face or head plate.
    traj[:, head] = traj[ref, head]
    lum[:, head] = lum[ref, head]


def build(out_dir: Path) -> dict:
    """Export both surfaces with shared point indices across time."""
    glbs = sorted((INFER_ROOT / 'glb' / SESSION).glob('*.glb'))
    scenes = [load_scene(glbs[idx]) for idx in RUN]
    # Same source grid and foreground threshold as Explore. Select once so
    # that the camera pixels never change at random between frames.
    grid = np.arange(IMG_SIZE ** 2).reshape(IMG_SIZE, IMG_SIZE)[::PIXEL_STRIDE, ::PIXEL_STRIDE]
    indices = np.concatenate([grid.ravel(), grid.ravel() + IMG_SIZE ** 2])
    lum = np.stack([scene['lum'][indices] for scene in scenes])
    visible = lum.max(axis=0) >= MIN_LUM
    # Fixed image crops exclude the mounting posts, tube and wheel.
    y, x = np.divmod(indices % IMG_SIZE ** 2, IMG_SIZE)
    left = (x >= 40) & (x < 245) & (y >= 30) & (y < 232) & ((y < 123) | (x > 72))
    right = (x >= 65) & (x < 300) & (y >= 38) & (y < 279) & ((y < 136) | (x < 268))
    visible &= np.where(indices < IMG_SIZE ** 2, left, right)
    # Use a single mid-clip camera pair for the entire sequence.
    ref = scenes[len(scenes) // 2]
    fg = ref['points'][indices[visible & (lum[len(scenes) // 2] >= 40)]]
    rot, center, scale = viewing_frame(fg, ref['cams'])
    sample = visible & (np.random.default_rng(42).random(indices.size) < 0.42)
    indices = indices[sample]
    lum = lum[:, sample]
    view_id = (indices >= IMG_SIZE ** 2).astype(np.uint8)
    traj = np.stack([(s['points'][indices] - center) @ rot.T * scale for s in scenes])
    align_clip(traj, lum, view_id, y[sample])
    # Both views see both paws. Keep the near foreleg in each camera crop
    # and reject samples that project across the midline. These image-space
    # bounds are specific to the ten Mouse A pairs above.
    row, col = y[sample], x[sample]
    lower = row > np.where(view_id == 0, 144, 166)
    far_paw = np.where(view_id == 0, col < 99, col > 187)
    wrong_side = np.where(view_id == 0, traj[:, :, 0] < 0, traj[:, :, 0] > 0)
    lum[lower & (far_paw | wrong_side)] = 0
    # Suppress isolated background points without moving foreground samples.
    lum[np.linalg.norm(traj, axis=2) > 1.15] = 0
    bound = float(np.abs(traj).max())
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
        'session': 'teaser-clip', 'version': 8,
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
