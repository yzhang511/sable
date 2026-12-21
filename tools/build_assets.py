"""Build the static assets of the SABLE project page.

Reads real SABLE zero-shot inference outputs (pixel-aligned Gaussian point clouds saved as
.glb, plus the render/target/depth .png grids) for held-out IBL sessions, and the paper PDF,
and writes compact web assets under ``static/``:

- ``static/data/ibl_<session>.bin`` + ``static/data/clouds.json``: quantized point clouds
  (int16 xyz + uint8 luminance per frame, shared pixel subset across frames so the page can
  tween between frames), camera frustums, and a default viewing frame.
- ``static/images/ibl/<session>_<frame>_{left,right}.jpg``: the two input views per frame.
- ``static/images/ibl/<session>_<frame>_depth_{left,right}.jpg``: monocular depth inputs.
- ``static/images/paper/*.jpg``: crops of paper figures (baselines, decoding, Cheese3D).

Run with an environment that has numpy, Pillow and PyMuPDF, e.g.::

    python tools/build_assets.py --pdf /path/to/sable.pdf
"""

import argparse
import json
import logging
import struct
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

logger = logging.getLogger('build_assets')

INFER_ROOT = Path(
    '/work/nvme/bfsr/xdai3/project3d/twoview3d_ckpts/beast_sable/'
    'ibl_pretrain_restricted_sessions/21047248/inference',
)
SESSIONS = {
    '4b00df29-3769-43be-bb40-128b1cba6d35': 'Mouse A',
    '781b35fd-e1f0-4d14-b2bb-95b7263082bb': 'Mouse B',
}
# one frame from every other consecutive-frame triplet in the 60 saved pairs
FRAME_IDX = list(range(0, 60, 6))
IMG_SIZE = 320
PIXEL_STRIDE = 2
MIN_LUM = 16
# png grid layout written by the inference script: rows render / target / depth, two columns
ROWS_Y = {'render': (26, 346), 'target': (372, 692), 'depth': (718, 1038)}
COLS_X = ((8, 328), (336, 656))
COMPONENT = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
N_COMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
# paper figure crops: (page number, clip rect in pt, dpi)
PAPER_CROPS = {
    'fig1_baselines': (2, (96, 63, 520, 176), 300),
    'fig3_decoded_frames': (7, (356, 80, 505, 228), 300),
    'fig3_decoded_clouds': (7, (243, 230, 505, 283), 300),
    'fig5_cheese3d_views': (15, (106, 284, 505, 335), 300),
    'fig5_cheese3d_recon': (15, (106, 338, 505, 425), 300),
    'fig6_cheese3d_nvs': (17, (160, 80, 455, 376), 300),
}


def read_glb(path: Path) -> tuple[dict, bytes]:
    """Read a binary glTF file.

    Args:
        path: path to the .glb file

    Returns:
        the parsed JSON chunk and the raw binary chunk
    """
    data = path.read_bytes()
    _, _, length = struct.unpack('<III', data[:12])
    offset = 12
    chunks = []
    while offset < length:
        chunk_len, _ = struct.unpack('<II', data[offset:offset + 8])
        chunks.append(data[offset + 8:offset + 8 + chunk_len])
        offset += 8 + chunk_len
    return json.loads(chunks[0]), chunks[1]


def accessor(gltf: dict, binary: bytes, idx: int) -> np.ndarray:
    """Return one glTF accessor as an (count, n_components) array.

    Args:
        gltf: parsed glTF JSON
        binary: binary buffer chunk
        idx: accessor index

    Returns:
        array view of the accessor data
    """
    acc = gltf['accessors'][idx]
    view = gltf['bufferViews'][acc['bufferView']]
    offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    n_comp = N_COMP[acc['type']]
    arr = np.frombuffer(
        binary,
        dtype=COMPONENT[acc['componentType']],
        count=acc['count'] * n_comp,
        offset=offset,
    )
    return arr.reshape(acc['count'], n_comp)


def load_scene(path: Path) -> dict[str, np.ndarray]:
    """Load points, luminance and the two camera frustums from a SABLE .glb scene.

    Args:
        path: path to the .glb file

    Returns:
        dict with ``points`` (N, 3), ``lum`` (N,), and ``cams`` (2, 5, 3) where each camera
        is [apex, 4 image-plane corners]
    """
    gltf, binary = read_glb(path)
    mesh_attr = [m['primitives'][0]['attributes'] for m in gltf['meshes']]
    points = accessor(gltf, binary, mesh_attr[0]['POSITION']).astype(np.float64)
    lum = accessor(gltf, binary, mesh_attr[0]['COLOR_0'])[:, :3].mean(1)
    cams = []
    for attr in mesh_attr[1:3]:
        verts = accessor(gltf, binary, attr['POSITION']).astype(np.float64)
        # trimesh camera marker: vertices (1, 6) form the apex, (0,5) (2,7) (3,8) (4,9) corners
        apex = verts[[1, 6]].mean(0)
        corners = [verts[[a, b]].mean(0) for a, b in ((0, 5), (2, 7), (3, 8), (4, 9))]
        cams.append(np.stack([apex, *corners]))
    return {'points': points, 'lum': lum, 'cams': np.stack(cams)}


def viewing_frame(points: np.ndarray, cams: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute a canonical frame: centered on the animal, viewed from between the cameras.

    Args:
        points: (N, 3) foreground points of the reference frame
        cams: (2, 5, 3) camera frustums

    Returns:
        rotation (3, 3) mapping world to view axes (x right, y up, z toward viewer), center
        (3,), and a scale that maps the robust cloud radius to 1
    """
    center = np.median(points, axis=0)
    apexes = cams[:, 0]
    toward_viewer = (apexes - center) / np.linalg.norm(apexes - center, axis=1, keepdims=True)
    z_axis = toward_viewer.mean(0)
    z_axis /= np.linalg.norm(z_axis)
    # world "up" is +y in these scenes; checked
    # visually: the head-fixation bar must end up at the top of the default view
    up = np.array([0.0, 1.0, 0.0])
    y_axis = up - np.dot(up, z_axis) * z_axis
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    rot = np.stack([x_axis, y_axis, z_axis])
    radius = np.percentile(np.linalg.norm(points - center, axis=1), 95)
    return rot, center, 1.0 / radius


def crop_tile(grid: Image.Image, row: str, col: int) -> Image.Image:
    """Crop one 320x320 tile from the inference png grid.

    Args:
        grid: the full render/target/depth png
        row: one of ``render``, ``target``, ``depth``
        col: 0 for the left camera, 1 for the right camera

    Returns:
        the cropped tile
    """
    y0, y1 = ROWS_Y[row]
    x0, x1 = COLS_X[col]
    return grid.crop((x0, y0, x1, y1))


def build_session(session: str, out_dir: Path) -> dict:
    """Export point clouds and input views for one held-out session.

    Args:
        session: IBL session id
        out_dir: site ``static`` directory

    Returns:
        manifest entry for the session
    """
    glbs = sorted((INFER_ROOT / 'glb' / session).glob('*.glb'))
    pngs = sorted((INFER_ROOT / 'png' / session).glob('*.png'))
    if len(glbs) < max(FRAME_IDX) + 1 or len(pngs) < max(FRAME_IDX) + 1:
        raise FileNotFoundError(f'expected >= {max(FRAME_IDX) + 1} scenes for {session}')
    scenes = [load_scene(glbs[idx]) for idx in FRAME_IDX]

    # shared pixel subset: a regular grid in each view, minus pixels dark in every frame
    n_pix = IMG_SIZE * IMG_SIZE
    yy, xx = np.meshgrid(
        np.arange(0, IMG_SIZE, PIXEL_STRIDE),
        np.arange(0, IMG_SIZE, PIXEL_STRIDE),
        indexing='ij',
    )
    grid_idx = (yy * IMG_SIZE + xx).ravel()
    idx_all = np.concatenate([grid_idx, grid_idx + n_pix])
    lum_max = np.max([s['lum'][idx_all] for s in scenes], axis=0)
    idx_keep = idx_all[lum_max >= MIN_LUM]
    view_id = (idx_keep >= n_pix).astype(np.uint8)
    logger.info(f'{session[:8]}: keeping {len(idx_keep)} of {len(idx_all)} grid points')

    ref = scenes[0]
    fg = ref['points'][idx_keep][ref['lum'][idx_keep] >= 40]
    rot, center, scale = viewing_frame(fg, ref['cams'])

    def to_view(x: np.ndarray) -> np.ndarray:
        return (x - center) @ rot.T * scale

    view_points = [to_view(s['points'][idx_keep]) for s in scenes]
    bound = float(np.ceil(np.percentile(np.abs(np.concatenate(view_points)), 99.9) * 10) / 10)
    quant = 32767.0 / bound

    blob = bytearray(view_id.tobytes())
    frames = []
    img_dir = out_dir / 'images' / 'ibl'
    img_dir.mkdir(parents=True, exist_ok=True)
    tag = session[:8]
    for frame_idx, scene, pts in zip(FRAME_IDX, scenes, view_points):
        xyz = np.clip(np.round(pts * quant), -32767, 32767).astype('<i2')
        lum = np.clip(scene['lum'][idx_keep], 0, 255).astype(np.uint8)
        frames.append({
            'pair': frame_idx,
            'xyz_offset': len(blob),
            'lum_offset': len(blob) + xyz.nbytes,
            'cams': np.round(to_view(scene['cams']), 4).tolist(),
            'left': f'static/images/ibl/{tag}_{frame_idx:02d}_left.jpg',
            'right': f'static/images/ibl/{tag}_{frame_idx:02d}_right.jpg',
        })
        blob += xyz.tobytes() + lum.tobytes()
        grid = Image.open(pngs[frame_idx]).convert('RGB')
        for col, side in enumerate(('left', 'right')):
            crop_tile(grid, 'target', col).convert('L').save(
                img_dir / f'{tag}_{frame_idx:02d}_{side}.jpg', quality=82,
            )
            if frame_idx == FRAME_IDX[0]:
                crop_tile(grid, 'depth', col).save(
                    img_dir / f'{tag}_{frame_idx:02d}_depth_{side}.jpg', quality=82,
                )
                crop_tile(grid, 'render', col).convert('L').save(
                    img_dir / f'{tag}_{frame_idx:02d}_render_{side}.jpg', quality=82,
                )
        # keep 4-byte alignment for the next Int16Array view
        blob += b'\0' * (-len(blob) % 4)

    data_dir = out_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    bin_name = f'ibl_{tag}.bin'
    (data_dir / bin_name).write_bytes(bytes(blob))
    logger.info(f'{session[:8]}: wrote {len(blob) / 1e6:.2f} MB')
    return {
        'session': session,
        'label': SESSIONS[session],
        'file': f'static/data/{bin_name}',
        'n_points': int(len(idx_keep)),
        'scale': bound / 32767.0,
        'frames': frames,
    }


def build_paper_crops(pdf: Path, out_dir: Path) -> None:
    """Render figure crops from the paper PDF.

    Args:
        pdf: path to the SABLE paper PDF
        out_dir: site ``static`` directory
    """
    doc = fitz.open(pdf)
    paper_dir = out_dir / 'images' / 'paper'
    paper_dir.mkdir(parents=True, exist_ok=True)
    for name, (page, rect, dpi) in PAPER_CROPS.items():
        pix = doc[page - 1].get_pixmap(dpi=dpi, clip=fitz.Rect(*rect))
        img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        img.save(paper_dir / f'{name}.jpg', quality=86)
        logger.info(f'paper crop {name}: {img.size}')


def main() -> None:
    """Parse arguments and build every asset."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--pdf', type=Path, required=True, help='path to the SABLE paper PDF')
    parser.add_argument(
        '--out',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'static',
        help='site static directory',
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    manifest = {'sessions': [build_session(s, args.out) for s in SESSIONS]}
    (args.out / 'data' / 'clouds.json').write_text(json.dumps(manifest, separators=(',', ':')))
    build_paper_crops(args.pdf, args.out)


if __name__ == '__main__':
    main()
