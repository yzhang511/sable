"""Export the two 3D teaser clips, each made of four held-out one-second test trials.

- ``teaser_spikes``: Mouse B, decoded from recorded spikes, with the decoded views.
- ``teaser_video``: Mouse A, reconstructed from the model's video features, with the video.

Both use the session's fine-tuned SABLE decoder. Decoding writes one file per trial to the
working directory, and ``--pack`` redoes only the cleanup and export from those files::

    cd /u/yzhang39/sable/decoded_work/teaser
    python build_teaser_trials.py [--pack]
    python build_teaser_trials.py --body-only

Each clip frame is a 60 Hz time bin, and every 6th bin is used, so the clips play in real
time at 10 frames per second.
"""

import json
from functools import lru_cache
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter,
    median_filter,
    minimum_filter,
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

LATENTS = Path('/work/hdd/bfsr/xdai3/project3d/twoview3d_ckpts/beast_sable/'
               'ibl_pretrain_restricted_sessions/21047248/latents')
VIDEO = Path('/work/hdd/bfsr/xdai3/IBL_data/synchronized/extracted_frames/eval')
BINS = list(range(0, 60, 6))
# Trials were chosen for visible paw movement. Outlines are in 320px image coordinates of the
# two fixed cameras (left, right): the mouse, the head plate and posts, the wheel, and the
# space where a paw can reach. ``nose`` is the snout tip and ``head_rows`` bounds the fixed head.
CLIPS = {
    'teaser_spikes': {
        'kind': 'spikes',
        'session': '781b35fd-e1f0-4d14-b2bb-95b7263082bb',
        'trials': (47, 4, 45, 27),
        'nose': ((38, 66), (258, 68)),
        'head_floor': -0.08,
        'head_rows': 85,
        'paw_light': 58,
        'mouse': (
            [
                [
                    (62, 0), (165, 0), (165, 20), (205, 32), (210, 58), (256, 62), (252, 118),
                    (232, 160), (205, 182), (160, 188), (125, 208), (92, 210), (60, 232),
                    (56, 222), (76, 185), (80, 150), (72, 100), (40, 92), (24, 66),
                ],
            ],
            [
                [
                    (60, 92), (60, 80), (130, 45), (160, 38), (165, 0), (232, 0), (270, 64),
                    (260, 92), (230, 112), (216, 150), (216, 184), (180, 182), (150, 178),
                    (145, 200), (120, 214), (70, 172),
                ],
            ],
        ),
        'rig': (
            [
                [
                    (165, 0), (320, 0), (320, 62), (258, 64), (255, 58), (210, 56), (205, 32),
                    (165, 20),
                ],
                [
                    (292, 62), (320, 62), (320, 320), (298, 320),
                ],
            ],
            [
                [
                    (0, 0), (160, 0), (160, 38), (130, 45), (55, 45), (50, 98), (0, 98),
                ],
                [
                    (0, 98), (24, 98), (37, 320), (0, 320),
                ],
            ],
        ),
        'wheel': (
            [
                [
                    (60, 232), (92, 206), (200, 186), (250, 235), (290, 320), (45, 320),
                    (44, 270),
                ],
            ],
            [
                [
                    (100, 215), (150, 178), (235, 198), (262, 208), (280, 245), (286, 320),
                    (52, 320), (70, 260),
                ],
            ],
        ),
        'reach': (
            [
                [
                    (60, 120), (76, 120), (80, 150), (76, 185), (56, 222), (50, 222), (54, 160),
                ],
            ],
            [
                [
                    (216, 150), (250, 140), (256, 205), (235, 198), (216, 184),
                ],
            ],
        ),
    },
    'teaser_video': {
        'kind': 'video',
        'session': '4b00df29-3769-43be-bb40-128b1cba6d35',
        'trials': (0, 7, 36, 10),
        'nose': ((48, 89), (291, 96)),
        'head_floor': -0.08,
        'head_rows': 110,
        'paw_light': 58,
        'mouse': (
            [
                [
                    (40, 88), (78, 34), (98, 30), (142, 40), (150, 58), (258, 60), (250, 110),
                    (214, 176), (150, 182), (78, 192), (88, 160), (94, 122), (58, 116),
                ],
            ],
            [
                [
                    (300, 92), (270, 48), (240, 40), (196, 46), (190, 78), (68, 84), (80, 140),
                    (124, 196), (180, 200), (252, 200), (228, 170), (222, 140), (280, 124),
                ],
            ],
        ),
        'rig': (
            [
                [
                    (142, 22), (320, 18), (320, 60), (166, 58), (142, 50),
                ],
                [
                    (278, 60), (320, 60), (320, 320), (278, 320),
                ],
            ],
            [
                [
                    (0, 38), (188, 28), (196, 46), (190, 72), (0, 80),
                ],
                [
                    (0, 80), (52, 86), (56, 320), (0, 320),
                ],
            ],
        ),
        'wheel': (
            [
                [
                    (74, 196), (100, 180), (214, 176), (256, 230), (278, 320), (52, 320),
                    (56, 250),
                ],
            ],
            [
                [
                    (124, 196), (252, 200), (284, 236), (300, 320), (72, 320), (92, 240),
                ],
            ],
        ),
        'reach': (
            [
                [
                    (74, 130), (94, 122), (88, 160), (74, 196),
                ],
            ],
            [
                [
                    (222, 140), (262, 135), (258, 200), (228, 170),
                ],
            ],
        ),
    },
}


def composite(order, centers, conics, radii, opacity, colors):
    """Front-to-back CPU splatting on white, matching the SABLE renderer's background."""
    image = np.zeros((320, 320), np.float32)
    trans = np.ones_like(image)
    for i in order:
        rx, ry = radii[i]
        if rx <= 0 or ry <= 0 or opacity[i] < 1/255:
            continue
        x, y = centers[i]
        a, b, c = conics[i]
        for row in range(max(0, int(y)-ry), min(320, int(y)+ry+1)):
            dy = row + 0.5 - y
            for col in range(max(0, int(x)-rx), min(320, int(x)+rx+1)):
                if trans[row, col] < 1e-4:
                    continue
                dx = col + 0.5 - x
                alpha = min(0.999, opacity[i]*np.exp(-0.5*(a*dx*dx + 2*b*dx*dy + c*dy*dy)))
                if alpha >= 1/255:
                    image[row, col] += trans[row, col]*alpha*colors[i]
                    trans[row, col] *= 1-alpha
    return image + trans


@lru_cache(maxsize=1)
def compiled_composite():
    from numba import njit
    return njit(composite)


def render(xyz, g, poses, intr):
    import torch
    from gsplat.cuda import _torch_impl as gs
    cov, _ = gs._quat_scale_to_covar_preci(
        g[:, 54:58], (g[:, 51:54]-3).clamp(-10, -2).exp(), compute_preci=False)
    opacity = (g[:, 58]-2).clamp_min(-10).sigmoid()
    K = torch.eye(3).repeat(2, 1, 1)
    K[:, [0, 1, 0, 1], [0, 1, 2, 2]] = intr
    radii, xy, depth, conic, _ = gs._fully_fused_projection(
        xyz, cov, poses.inverse(), K, 320, 320, near_plane=0.2)
    views = []
    for i in range(2):
        color = gs._spherical_harmonics(3, xyz-poses[i, :3, 3], g[:, 3:51].reshape(-1, 16, 3))
        gray = (color+0.5).clamp_min(0).mean(-1)
        views.append(compiled_composite()(depth[i].argsort().numpy(), xy[i].numpy(), conic[i].numpy(),
                               radii[i].numpy(), opacity.numpy(), gray.numpy()))
    return np.clip(np.stack(views)*255, 0, 255).astype('uint8')


def session_dir(session):
    """Return the folder with a session's cameras and estimated tokens."""
    return LATENTS / 'img_tokens_compressed' / session


def load_tokens(clip, trial):
    """Load the latent image tokens of one test trial at ``BINS``.

    Args:
        clip: Entry of ``CLIPS``.
        trial: Test trial index.

    Returns:
        Tokens (frames, 800, 768), decoded from spikes or computed from the video.
    """
    session = clip['session']
    if clip['kind'] == 'spikes':
        folder = session_dir(session) / 'img_tokens_compressed_estimated' / session / 'test'
        saved = np.load(folder / f'img_tokens_estimated_neuraltrial{trial:04}.npz')
        meta = json.loads(saved['meta_json'].item())
        assert meta['split'] == 'test' and not meta['mean_baseline']
        assert meta['trial_row_in_split'] == trial
        return saved['z'][0][BINS]
    tokens = {}
    for path in sorted((LATENTS / 'img_tokens' / session / 'test').glob('*.npz')):
        batch = np.load(path, allow_pickle=True)
        # each file holds half of one trial, with the bins out of order
        if batch['neural_trial_idx'][0] != trial:
            continue
        values = batch['z']
        tokens.update({int(b): values[i] for i, b in enumerate(batch['neural_bin_idx'])})
    return np.stack([tokens[b] for b in BINS])


def video_frame(session, trial, b):
    """Load the two camera images of one time bin at the model's input size."""
    views = []
    for side in ('left', 'right'):
        folder = VIDEO / f'{side}Camera.video' / f'_iblrig_{side}Camera.downsampled.{session}'
        with Image.open(folder / 'test' / f'interval{trial}timebin{b}.png') as image:
            views.append(np.asarray(image.convert('L').resize((320, 320), Image.BICUBIC)))
    return np.stack(views)


def decode(clip, trial):
    import torch
    with torch.inference_mode():
        _decode(clip, trial)


def _decode(clip, trial):
    import torch
    import torch.nn.functional as F
    """Turn one trial's tokens into 3D points and save them with the matching views."""
    session = clip['session']
    cameras = np.load(session_dir(session) / 'img_tokens_camera_parameters.npz')
    path = (session_dir(session) / 'img_tokens_compressed_estimated' / session
            / 'finetuned_decoder_1e-4' / 'finetuned_decoder_best.ckpt')
    weights = torch.load(path, weights_only=True, mmap=True, map_location='cpu')['state_dict']
    tokens = torch.from_numpy(load_tokens(clip, trial)).float()
    y, x = torch.meshgrid(torch.arange(320), torch.arange(320), indexing='ij')
    clouds, images, poses = [], [], []
    for i, b in enumerate(BINS):
        def camera(key):
            return torch.from_numpy(cameras['test_'+key+'_out'][trial, b]).float()

        # Sable.predict_frame_from_all_tokens, in pixel order for point sampling
        norm = F.layer_norm(tokens[i], (768,), weights['image_token_decoder.0.weight'])
        raw = F.linear(norm, weights['image_token_decoder.1.weight'])
        g = raw.reshape(2, 20, 20, 16, 16, 59).permute(0, 1, 3, 2, 4, 5).reshape(-1, 59)
        pose = camera('c2w_input')
        fx, fy, cx, cy = (camera('fxfycxcy_input')*320).T[:, :, None, None]
        rays = torch.stack(((x+0.5-cx)/fx, (y+0.5-cy)/fy, torch.ones(2, 320, 320)), -1)
        rays = F.normalize(rays.reshape(2, -1, 3) @ pose[:, :3, :3].mT, dim=-1)
        depth = g[:, :3].mean(-1).sigmoid().reshape(2, -1, 1)*8
        xyz = (pose[:, None, :3, 3] + rays*depth).reshape(-1, 3)
        clouds.append(xyz.numpy())
        poses.append(pose.numpy())
        if clip['kind'] == 'spikes':
            images.append(render(xyz, g, camera('c2w_target'), camera('fxfycxcy_target')))
        else:
            images.append(video_frame(session, trial, b))
    np.savez(trial_file(clip, trial), xyz=np.stack(clouds), pose=np.stack(poses),
             images=np.stack(images), bins=BINS)


def trial_file(clip, trial):
    """Name of the working file for one decoded trial."""
    return f'{clip["kind"]}_{clip["session"][:4]}_t{trial}.npz'


def region_masks(clip):
    """Label the head-fixed scene in each 320px view.

    Args:
        clip: Entry of ``CLIPS``.

    Returns:
        Integer array (2, 320, 320): 0 unused, 1 mouse, 2 head plate and post, 3 wheel,
        4 free space that a paw can enter.
    """
    labels = []
    for side in range(2):
        image = Image.new('L', (320, 320))
        draw = ImageDraw.Draw(image)
        for value, name in ((4, 'reach'), (3, 'wheel'), (1, 'mouse'), (2, 'rig')):
            for polygon in clip[name][side]:
                draw.polygon(polygon, fill=value)
        labels.append(np.asarray(image))
    return np.stack(labels)


def clean(xyz, poses, labels, clip, dynamic=False):
    """Denoise depth along each camera ray and remove camera drift and offset.

    Args:
        xyz: Predicted Gaussian centers (frames, 2, 320, 320, 3).
        poses: Camera-to-world input poses (frames, 2, 4, 4).
        labels: Scene regions from region_masks.
        clip: Entry of ``CLIPS``.

    Returns:
        Cleaned centers, a mask of samples on continuous surfaces, and the nose position.
    """
    origin = poses[:, :, None, None, :3, 3]
    depth = np.linalg.norm(xyz-origin, axis=-1)
    rays = (xyz-origin)/depth[..., None]
    smooth = median_filter(depth, (1, 1, 9, 9))
    # a depth jump inside a small window marks a flying pixel at a silhouette
    jump = maximum_filter(smooth, (1, 1, 5, 5))-minimum_filter(smooth, (1, 1, 5, 5))
    valid = (jump < 0.12) & (smooth < 1.6)
    # average within a surface only, so silhouettes stay sharp
    weight = gaussian_filter(valid.astype(float), (0, 0, 2.5, 2.5))
    smooth = gaussian_filter(np.where(valid, smooth, 0), (0, 0, 2.5, 2.5))/np.maximum(weight, 1e-3)
    # The real cameras are fixed, so frame-to-frame pose changes are prediction drift.
    # Place every frame from one reference pose, which keeps each point on its own
    # image pixel, and cancel depth scale changes using the fixed head and plate.
    ref = len(BINS)//2
    rows = np.arange(320)[None, :, None]
    fixed = (labels == 2) | ((labels == 1) & (rows < clip['head_rows']))
    for side in range(2):
        for t in range(len(xyz)):
            use = fixed[side] & valid[t, side] & valid[ref, side]
            smooth[t, side] *= np.median(smooth[ref, side][use]/smooth[t, side][use])
    # the head is clamped, so hold it and the plate at their typical depth, fading out over
    # the lower face; the paws are never averaged over time
    hold = np.clip((clip['head_rows']+15-rows)/30, 0, 1)*(labels == 1)+(labels == 2)
    if dynamic:
        hold = (labels == 2).astype(float)
    known = np.where(valid, smooth, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        typical = np.nanmedian(known, axis=0)
    typical = np.where(np.isfinite(typical), typical, smooth[ref])
    solid = (hold > 0.5) & (valid.mean(0) >= 0.5)
    smooth = np.where(valid, smooth, typical)
    smooth = hold*typical+(1-hold)*smooth
    valid = np.where(hold > 0.5, solid, valid)
    points = origin[ref]+rays[ref]*smooth[..., None]
    # the two predicted poses disagree slightly: shift each view as a rigid whole so
    # that both observations of the nose tip meet halfway
    tips = [np.median(points[ref, side, y-6:y+7, x-6:x+7].reshape(-1, 3), axis=0)
            for side, (x, y) in enumerate(clip['nose'])]
    middle = np.mean(tips, axis=0)
    print('nose offset between views', tips[1]-tips[0])
    for side in range(2):
        points[:, side] += middle-tips[side]
    return points, valid, middle


def seam_edges(coords, lum, view, midline):
    """Trace where each camera's half of the mouse ends at the midline.

    Args:
        coords: Viewer coordinates of the mouse samples (frames, points, 3).
        lum: Luminance, 0 where hidden (frames, points).
        view: Camera index of each sample.
        midline: Lateral position of the nose.

    Returns:
        Slice heights (slices,) and edge x, z per camera (2, slices, 2), fixed over time.
    """
    points = np.median(coords, axis=0)
    shown = (lum > 0).mean(0) >= 0.7
    heights = np.arange(-0.40, 0.42, 0.03)
    edges = np.full((2, len(heights), 2), np.nan)
    for side, sign in ((0, 1), (1, -1)):
        for i, y in enumerate(heights):
            near = (shown & (view == side) & (np.abs(points[:, 1]-y) < 0.03)
                    & (np.abs(points[:, 0]-midline) < 0.16))
            if near.sum() < 8:
                continue
            x, z = points[near][:, 0], points[near][:, 2]
            front = z >= np.percentile(z, 40)
            x, z = x[front], z[front]
            edge = np.percentile(sign*x, 5)
            edges[side, i] = sign*edge, np.median(z[sign*x < edge+0.04])
        for axis in range(2):
            known = np.isfinite(edges[side, :, axis])
            values = np.interp(heights, heights[known], edges[side, known, axis])
            edges[side, :, axis] = gaussian_filter1d(values, 1.5, mode='nearest')
    return heights, edges


def join_halves(coords, lum, view, region, midline):
    """Close the crease between the two camera halves, as in the video-derived clip.

    Each camera keeps its own side of the animal. The two edges are then eased together
    in depth, tapering to zero away from the midline and above the paws, and the strip
    left between them is interpolated.

    Args:
        coords: Viewer coordinates (frames, points, 3), edited in place.
        lum: Luminance (frames, points), edited in place.
        view: Camera index of each point.
        region: Scene region of each point, 1 for the mouse.
        midline: Lateral position of the nose.

    Returns:
        Interpolated points (frames, fill, 3), their luminance and camera index.
    """
    side = np.where(view == 0, 1, -1)
    lum[(region != 2) & (side*(coords[..., 0]-midline) < -0.01)] = 0
    mouse = region == 1
    heights, edges = seam_edges(coords[:, mouse], lum[:, mouse], view[mouse], midline)
    middle = edges[..., 1].mean(0)
    for camera in range(2):
        pick = mouse & (view == camera)
        x, y = coords[:, pick, 0], coords[:, pick, 1]
        near = np.clip(1-np.abs(x-midline)/0.24, 0, 1)
        near = near**2*(3-2*near)*np.clip((y+0.36)/0.12, 0, 1)
        coords[:, pick, 2] += near*np.interp(y, heights, middle-edges[camera, :, 1])

    # walk down the face at even arc length, so steep areas such as the chin get as many
    # samples as flat ones, and fit depth to the local slope of the decoded points
    points = np.median(coords, axis=0)
    real = mouse & ((lum > 0).mean(0) >= 0.7)
    band = points[real & (np.abs(points[:, 0]-midline) < 0.24) & (points[:, 1] > -0.42)]
    band = band[band[:, 2] > np.interp(band[:, 1], heights, middle)-0.16]
    rng = np.random.default_rng(47)
    dense = np.linspace(-0.30, 0.42, 400)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(dense), np.diff(np.interp(dense, heights, middle))))]
    rows = np.interp(np.arange(0, arc[-1], 0.0135), arc, dense)
    solid = cKDTree(points[real])
    fill = []
    for y in rows:
        for x in np.arange(midline-0.15, midline+0.15, 0.0135):
            spot = np.array([x, y])+rng.uniform(-0.005, 0.005, 2)
            offset = band[:, :2]-spot
            weight = np.exp(-0.5*(offset**2).sum(1)/0.035**2)
            near = weight > 0.02
            if near.sum() < 12:
                continue
            design = np.column_stack((offset[near], np.ones(near.sum())))
            root = np.sqrt(weight[near])
            plane = np.linalg.lstsq(design*root[:, None], band[near, 2]*root, rcond=None)[0]
            # keep the fit inside the depth range of the points that support it
            z = np.clip(plane[2], *np.percentile(band[near, 2], [15, 95]))
            sample = np.array([*spot, z])
            if solid.query(sample)[0] > 0.0125:
                fill.append(sample)
    fill = np.array(fill)
    # tone comes from the nearest decoded points in the same frame
    tones = np.zeros((len(coords), len(fill)))
    for t, light in enumerate(lum):
        real = np.flatnonzero(mouse & (light > 0))
        distance, nearest = cKDTree(coords[t, real]).query(fill, 12)
        weight = np.exp(-(distance/0.05)**2)+1e-6
        tones[t] = (weight*light[real][nearest]).sum(1)/weight.sum(1)
    print('filled', len(fill), 'of', int(mouse.sum()), 'mouse points')
    camera = (fill[:, 0] < midline).astype(int)
    return np.repeat(fill[None], len(coords), axis=0), np.maximum(tones, 16), camera


def rebuild_head(coords, lum, region, midline, floor):
    """Resample the clamped head as one continuous surface through both camera halves.

    The head is described by its distance from a vertical axis as a function of angle and
    height. A robust smooth fit to the decoded points of both cameras removes the crease and
    the ragged crown, and even sampling removes the thin strip along the midline.

    Args:
        coords: Viewer coordinates (frames, points, 3).
        lum: Luminance, 0 where hidden (frames, points).
        region: Scene region of each point, 1 for the mouse.
        midline: Lateral position of the nose.
        floor: Lowest height of the rebuilt part, above the reach of the paws.

    Returns:
        Mask of the points that the surface replaces, surface points (frames, new, 3), their
        luminance and camera index.
    """
    axis = np.array([midline, -0.30])
    points = np.median(coords, axis=0)
    seen = (region == 1) & ((lum > 0).mean(0) >= 0.7)
    # the two samplings mix over a band, so the lower border of the head does not show
    rng = np.random.default_rng(7)
    replaced = (region == 1) & (points[:, 1] > floor+rng.uniform(-0.06, 0.06, len(points)))
    use = points[seen & (points[:, 1] > floor-0.12)]
    offset = use[:, [0, 2]]-axis
    angle, radius = np.arctan2(offset[:, 0], offset[:, 1]), np.hypot(*offset.T)

    # grid over angle and height with cells of about 0.01 on the surface
    step_a, step_y = 0.02, 0.01
    angles = np.arange(-2.4, 2.4, step_a)
    heights = np.arange(floor-0.12, use[:, 1].max()+0.05, step_y)
    cell = (np.clip(np.rint((angle-angles[0])/step_a).astype(int), 0, len(angles)-1),
            np.clip(np.rint((use[:, 1]-heights[0])/step_y).astype(int), 0, len(heights)-1))
    good = np.ones(len(use))
    for _ in range(4):
        fits = []
        # wide kernels only decide where narrow ones find no points
        for sigma, trust in ((2.2, 1.0), (6.0, 0.03), (14.0, 0.001)):
            total, weight = np.zeros((2, len(angles), len(heights)))
            np.add.at(total, cell, good*radius)
            np.add.at(weight, cell, good)
            total, weight = (gaussian_filter(v, sigma, mode='constant') for v in (total, weight))
            fits.append((trust*total, trust*weight))
        surface = sum(f[0] for f in fits)/(sum(f[1] for f in fits)+1e-9)
        good = 1/(1+((radius-surface[cell])/0.025)**2)
    surface = gaussian_filter(surface, 1.3, mode='nearest')

    # one even outline: smooth the top edge over angle, which closes the crown notch
    count = np.zeros((len(angles), len(heights)))
    np.add.at(count, cell, 1)
    dense = gaussian_filter(count, 2.0, mode='constant') > 0.12
    filled = dense.any(1)
    top = np.where(filled, len(heights)-1-dense[:, ::-1].argmax(1), 0).astype(float)
    top = np.interp(angles, angles[filled], top[filled])
    top = gaussian_filter1d(median_filter(top, 25, mode='nearest'), 5, mode='nearest')
    span = np.flatnonzero(filled)

    # spread samples evenly by dart throwing over the surface area
    ia = rng.uniform(span[0], span[-1], 240000)
    iy = rng.uniform((floor-0.06-heights[0])/step_y, len(heights)-1, len(ia))
    column = np.rint(ia).astype(int)
    inside = iy < top[column]
    # keep open areas open, except across the face where the halves meet
    closed = gaussian_filter(count, 5.0, mode='constant') > 0.05
    front = np.abs(angles[column]) < 0.6
    inside &= front | closed[column, np.rint(iy).astype(int)]
    ia, iy = ia[inside], iy[inside]
    a = angles[0]+ia*step_a
    dist = map_coordinates(surface, [ia, iy], order=1, mode='nearest')
    new = np.column_stack((axis[0]+dist*np.sin(a), heights[0]+iy*step_y, axis[1]+dist*np.cos(a)))
    tree = cKDTree(new)
    alive = np.ones(len(new), bool)
    for i, near in enumerate(tree.query_ball_point(new, 0.0095)):
        if alive[i]:
            alive[near] = False
            alive[i] = True
    alive &= new[:, 1] > floor+rng.uniform(-0.06, 0.06, len(new))
    new, ia, iy, a = new[alive], ia[alive], iy[alive], a[alive]

    # surface normals give the face its roundness under a soft light from above the nose
    slope_a, slope_y = np.gradient(surface, step_a, step_y)
    slope_a, slope_y, dist = (map_coordinates(v, [ia, iy], order=1, mode='nearest')
                              for v in (slope_a, slope_y, surface))
    out = np.column_stack((np.sin(a), np.zeros(len(a)), np.cos(a)))
    along = np.column_stack((np.cos(a), np.zeros(len(a)), -np.sin(a)))
    normal = out-along*(slope_a/dist)[:, None]-np.array([0, 1, 0])*slope_y[:, None]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    light = np.array([0, 0.5, 0.87])
    shade = 0.62+0.5*np.clip(normal @ light, 0, 1)
    fade = np.clip((new[:, 1]-floor)/0.12, 0, 1)
    shade = 1+(shade-1)*fade

    # tone from the decoded points of the same frame, blended more widely at the midline
    width = 0.007+0.027*np.exp(-((new[:, 0]-midline)/0.05)**2)
    tones = np.zeros((len(coords), len(new)))
    for t, level in enumerate(lum):
        real = np.flatnonzero((region == 1) & (level > 0))
        distance, nearest = cKDTree(coords[t, real]).query(new, 24)
        weight = np.exp(-0.5*((distance-distance[:, :1])/width[:, None])**2)
        tones[t] = (weight*level[real][nearest]).sum(1)/weight.sum(1)
    # bring out local detail such as the eyes, which the point spacing washes out
    distance, nearest = cKDTree(new).query(new, 120)
    weight = np.exp(-0.5*(distance/0.05)**2)
    around = (weight*tones[:, nearest]).sum(-1)/weight.sum(-1)
    tones = around+(tones-around)*(1+0.9*fade)
    print('head', int(replaced.sum()), 'decoded points resampled as', len(new))
    camera = (new[:, 0] < midline).astype(int)
    tones = np.clip(tones*shade, 16, 255)
    return replaced, np.repeat(new[None], len(coords), axis=0), tones, camera


def bridge_crown(name, coords, lum, view, region):
    """Add a thin strip across the upper join in these two normalized clips."""
    # Control points along the rim (x, y, z), in viewer coordinates.
    rims = {
        'teaser_spikes': [(-.085, .476, .204), (.005, .489, .205), (.096, .482, .207)],
        'teaser_video': [(-.065, .386, .308), (.020, .413, .311), (.146, .431, .304)],
    }
    x, y, z = np.array(rims[name]).T
    points = coords[0]
    crown = np.flatnonzero((region == 1) & (points[:, 1] > y.min()-.06))
    tree = cKDTree(points[crown])
    rng = np.random.default_rng(42)
    u = rng.uniform(x.min(), x.max(), 3000)
    drop = rng.uniform(0, .042, len(u))
    candidates = np.column_stack((u, np.interp(u, x, y)-drop,
                                  np.interp(u, x, z)+.41*drop))
    # Only fill empty space in front of the recessed surface. Keep the
    # spacing of the resampled head and borrow tone from the same frame.
    distance, near = tree.query(candidates, 6)
    added, neighbors = [], []
    for p, d, ids in zip(candidates, distance, crown[near]):
        if d[0] < .0095 or p[2] < points[ids, 2].mean()-.003:
            continue
        if added and np.min(np.linalg.norm(added-p, axis=1)) < .012:
            continue
        added.append(p)
        neighbors.append(ids)
    i = np.count_nonzero(region == 1)
    extra = np.broadcast_to(added, (len(coords), len(added), 3))
    tones = lum[:, neighbors].mean(axis=2).round().astype(lum.dtype)
    sides = view[np.array(neighbors)[:, 0]]
    return (np.concatenate((coords[:, :i], extra, coords[:, i:]), axis=1),
            np.concatenate((lum[:, :i], tones, lum[:, i:]), axis=1),
            np.insert(view, i, sides), np.insert(region, i, np.ones(len(added), int)))


def bridge_face(coords, lum, view, region):
    """Sample a curved join between fixed cheeks, leaving both clouds intact."""
    points = coords[0]
    x, y, z = points.T
    fixed = (region == 1) & (lum > 0).all(0) & (coords == points).all((0, 2))
    upper = fixed & (y > .1) & (y < .35)
    mid = (x[upper & (view == 0)].min()+x[upper & (view == 1)].max())/2
    face = fixed & (abs(x-mid) < .16) & (y > -.27) & (z > -.14)
    ids = np.flatnonzero(face)
    tree = cKDTree(points[ids])
    rng = np.random.default_rng(93)

    rows = np.arange(-.235, y[face].max()-.055, .005)
    samples = []
    for row in rows:
        width = np.interp(row, [-.22, -.08], [.055, .085])
        # Fit a tangent on either side at the same height. The vertical
        # term follows the slope under the nose instead of averaging it away.
        ends = []
        for edge in (mid-width, mid+width):
            dx, dy = x[ids]-edge, y[ids]-row
            weight = np.exp(-.5*((dx/.025)**2+(dy/.018)**2))
            use = weight > .025
            if weight.sum() < 2.5:
                break
            design = np.column_stack((np.ones(use.sum()), dx[use], dy[use]))
            root = np.sqrt(weight[use])
            fit = np.linalg.lstsq(design*root[:, None], z[ids[use]]*root, rcond=None)[0]
            ends.append(fit[:2])
        if len(ends) != 2:
            continue
        # Cubic Hermite cross-section. Limit the slopes to avoid overshoot
        # where the cheek turns steeply away from the viewer.
        (left, a), (right, b) = ends
        u = rng.uniform(.04, .96, 36)
        depth = left+(right-left)*u*u*(3-2*u)
        depth += 2*width*u*(1-u)*((1-u)*np.clip(a, -1, 1)-u*np.clip(b, -1, 1))
        samples.extend(np.column_stack((mid+width*(2*u-1), np.full_like(u, row), depth)))

    if not samples:
        return coords, lum, view, region
    samples = rng.permutation(samples)
    dist, near = tree.query(samples, 8)
    neighbors = ids[near]
    # Keep only sparse, outward-facing additions within two point spacings.
    gaps = (dist[:, 0] > .008) & (dist[:, 0] < .024)
    gaps &= samples[:, 2] >= z[neighbors].mean(1)-.002
    added, source = [], []
    for p, group in zip(samples[gaps], neighbors[gaps]):
        if added and np.min(np.linalg.norm(added-p, axis=1)) < (.016 if p[1] > 0 else .013):
            continue
        added.append(p)
        source.append(group)
    if not added:
        return coords, lum, view, region
    i = np.count_nonzero(region == 1)
    extra = np.broadcast_to(added, (len(coords), len(added), 3))
    tones = lum[:, source].mean(axis=2)
    # Reduce brightness where the extra samples overlap dense fur.
    gain = np.interp(extra[0, :, 1], [-.14, .04], [1, .72])
    tones = np.maximum(16, np.rint(tones*gain)).astype(lum.dtype)
    sides = (extra[0, :, 0] < mid).astype(view.dtype)
    return (np.concatenate((coords[:, :i], extra, coords[:, i:]), axis=1),
            np.concatenate((lum[:, :i], tones, lum[:, i:]), axis=1),
            np.insert(view, i, sides), np.insert(region, i, np.ones(len(added), int)))


def balance_muzzle(coords, lum, view, region):
    """Match broad exposure differences across the fixed muzzle."""
    points = coords[0]
    x, y, z = points.T
    fixed = (region == 1) & (coords == points).all((0, 2)) & (lum >= 16).all(0)
    upper = fixed & (y > .1) & (y < .35)
    mid = (x[upper & (view == 0)].min()+x[upper & (view == 1)].max())/2
    band = fixed & (abs(x-mid) < .15) & (y > -.13) & (z > -.08)
    ids = np.flatnonzero(band)
    xy = points[ids, :2]
    mirrored = xy.copy()
    mirrored[:, 0] = 2*mid - xy[:, 0]
    tree = cKDTree(xy)
    typical = np.median(lum[:, ids], axis=0)

    def local_level(locations):
        distance, near = tree.query(locations, k=32)
        weight = np.exp(-.5*(distance/.03)**2)
        return (weight*typical[near]).sum(1)/weight.sum(1)

    # Taper at the rim and where the opposite cheek has no matching samples.
    taper = np.clip((.15-abs(x[ids]-mid))/.065, 0, 1)
    taper *= np.clip((y[ids]+.13)/.08, 0, 1)
    taper *= np.clip(1-tree.query(mirrored)[0]/.035, 0, 1)
    offset = taper*np.clip((local_level(mirrored)-local_level(xy))*.45, -18, 18)
    lum[:, ids] = np.clip(np.rint(lum[:, ids]+offset), 16, 255)


def straighten_posts(coords, lum, view, region):
    """Remove post lean around the top attachment, preserving the measured scatter."""
    for side in (0, 1):
        post = (region == 2) & (view == side) & (lum[0] > 0)
        y = coords[0, :, 1]
        # Fit the shaft below the plate. Bin medians limit the effect of stray points.
        centers = []
        for height in np.arange(-.75, .21, .1):
            band = post & (abs(y-height) < .05)
            if band.sum() >= 6:
                centers.append(np.median(coords[0, band], axis=0))
        if len(centers) < 3:
            continue
        centers = np.asarray(centers)
        slopes = np.polyfit(centers[:, 1], centers[:, [0, 2]], 1)[0]
        for axis, slope in zip((0, 2), slopes):
            offset = np.maximum(.23-coords[:, post, 1], 0)
            coords[:, post, axis] += slope*offset*(lum[:, post] > 0)


def register_wheel(name, coords, lum, view, region, images):
    """Sample the visible tire arc and rim in a shared axle coordinate system."""
    wheel = region == 3
    count = int(wheel.sum())
    # Wheel center, top of tread and front edge in each clip's coordinates.
    cx, top, front = (.025, -.385, -.075) if name == 'teaser_video' else (.025, -.43, -.05)
    radius = .61
    rng = np.random.default_rng(18)
    # Stagger points across the tread and avoid coincident sheets at the join.
    across = 23
    rows = int(.66*count/across)
    a, d = np.indices((rows, across))
    angle = ((a.ravel()+rng.random(a.size))/rows-.5)*2.63
    depth = (d.ravel()+rng.random(d.size))/across
    rest = count-len(angle)
    rim_x, rim_y = rng.uniform([-1, .27], [1, 1], (rest*3, 2)).T
    rim = np.flatnonzero(rim_x**2+rim_y**2 < 1)[:rest]
    x = np.r_[np.sin(angle), rim_x[rim]]
    y = np.r_[np.cos(angle), rim_y[rim]]
    depth = np.r_[depth, np.zeros(rest)]
    coords[:, wheel] = np.column_stack((cx+radius*x, top+radius*(y-1), front-.40*depth))
    right = x < 0
    view[wheel] = right
    # Map the common arc into the 320px left and right camera crops.
    u = np.where(right, 222+77*x+22*y-90*depth, 121+72*x-22*y+91*depth)
    v = np.where(right, 373-170*y-10*depth, 350-164*y-14*depth)
    if name == 'teaser_spikes':
        v += np.where(right, 1, 22)
    pixels = images[:, right.astype(int), np.rint(v).astype(int).clip(0, 319),
                    np.rint(u).astype(int).clip(0, 319)]
    # Replace bright paw occlusions with the darker tire from the other frames.
    rubber = np.where(pixels > 48, np.percentile(pixels, 10, axis=0), pixels)
    lum[:, wheel] = np.clip(16+1.45*rubber+9*depth, 16, 70).astype('u1')


def pack(name, clip):
    """Clean and sample both decoded views, then quantize them for cloud.js."""
    out = Path(__file__).resolve().parents[1] / 'static'
    trials = [np.load(trial_file(clip, trial)) for trial in clip['trials']]
    images = np.concatenate([t['images'] for t in trials])
    poses = np.concatenate([t['pose'] for t in trials])
    xyz = np.concatenate([t['xyz'] for t in trials]).reshape(-1, 2, 320, 320, 3)
    n_frames = len(images)
    dynamic = name == 'dec_body'
    sheet = np.concatenate([np.hstack(im) for im in images])
    if not dynamic:
        Image.fromarray(sheet).save(out / f'images/ibl/{name.replace("_", "-")}.webp', quality=88)

    labels = region_masks(clip)
    xyz, valid, nose = clean(xyz, poses, labels, clip, dynamic)

    # keep the same pixels over time, denser on the mouse, ordered mouse, rig, wheel
    # one random pixel per cell avoids visible scan lines
    rng = np.random.default_rng(12)
    grids = []
    for step in (3, 4, 2):
        cells = np.arange(0, 320-step, step)
        row, col = np.meshgrid(cells, cells, indexing='ij')
        grid = np.zeros((2, 320, 320), bool)
        for side in range(2):
            grid[side, row+rng.integers(step, size=row.shape),
                 col+rng.integers(step, size=col.shape)] = True
        grids.append(grid)
    # the chest and paws keep their decoded points, so sample them finely to match the head
    body = (labels == 1) & (np.arange(320)[None, :, None] >= clip['head_rows'])
    keep = np.where(labels == 1, grids[0], grids[1])
    keep = np.where(body, grids[2], keep) & (labels > 0) & (labels < 4) & (valid.mean(0) >= 0.7)
    idx = np.flatnonzero(keep)
    region = labels.ravel()[idx]
    lum = images.reshape(n_frames, -1)[:, idx].astype(float)
    # light fur saturates the viewer's tone curve, so scale the mouse down
    lum[:, region == 1] *= 0.6
    # dark fur and tire are real surfaces: lift them to the viewer's visible minimum
    lum = np.maximum(lum, 16)
    lum[~valid.reshape(n_frames, -1)[:, idx]] = 0

    # a paw on the wheel is brighter than the tire: per frame, show it as mouse, not wheel
    rows = np.arange(320)[None, None, :, None]
    bright = gaussian_filter(images.astype(float), (0, 0, 1.5, 1.5)) > clip['paw_light']
    paw = (bright & (rows < 285) & (labels >= 3) & valid).reshape(n_frames, -1)
    lum[:, region == 3] *= ~paw[:, idx[region == 3]]
    fine = np.flatnonzero(grids[0].ravel() & paw.any(0))
    lum_paw = np.maximum(images.reshape(n_frames, -1)[:, fine], 60)*paw[:, fine]
    idx = np.concatenate([fine, idx])
    region = np.concatenate([np.ones(len(fine), int), region])
    lum = np.concatenate([lum_paw, lum], axis=1).astype('u1')
    order = np.argsort(region, kind='stable')
    idx, region, lum = idx[order], region[order], lum[:, order]

    # flip OpenCV y,z to the viewer convention
    flip = np.array([1, -1, -1])
    xyz = xyz.reshape(n_frames, -1, 3)[:, idx]*flip
    center = np.median(xyz[0, region == 1], axis=0)
    cameras = poses[0][:, :3, 3]*flip
    z = (cameras-center).mean(0)
    z[1] = 0
    z /= np.linalg.norm(z)
    up = np.array([0, 1, 0])
    rot = np.stack([np.cross(up, z), up, z]).T
    coords = (xyz-center) @ rot
    size = np.percentile(np.linalg.norm(coords[0][lum[0] > 0], axis=-1), 95)
    coords /= size
    midline = float(((nose*flip-center) @ rot / size)[0])
    print('midline', midline)
    view = (idx >= 320*320).astype('u1')
    if not dynamic:
        fill, fill_lum, fill_view = join_halves(coords, lum, view, region, midline)
        coords = np.concatenate([coords, fill], axis=1)
        lum = np.concatenate([lum, fill_lum.astype('u1')], axis=1)
        view = np.concatenate([view, fill_view.astype('u1')])
        region = np.concatenate([region, np.ones(len(fill_view), int)])
        replaced, head, head_lum, head_view = rebuild_head(coords, lum, region, midline,
                                                           clip['head_floor'])
        coords = np.concatenate([coords[:, ~replaced], head], axis=1)
        lum = np.concatenate([lum[:, ~replaced], head_lum.astype('u1')], axis=1)
        view = np.concatenate([view[~replaced], head_view.astype('u1')])
        region = np.concatenate([region[~replaced], np.ones(len(head_view), int)])
        order = np.argsort(region, kind='stable')
        coords, lum, view, region = coords[:, order], lum[:, order], view[order], region[order]

    # drop leftover strays: small groups detached from the scene in the same frame
    for points, light in zip(coords, lum):
        shown = np.flatnonzero(light)
        pairs = cKDTree(points[shown]).query_pairs(0.07, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(shown),)*2)
        group = connected_components(graph, directed=False)[1]
        light[shown[np.bincount(group)[group] < 150]] = 0
    coords[lum == 0] = 0
    scale = float(np.abs(coords).max()/32767)
    if not dynamic:
        coords, lum, view, region = bridge_crown(name, coords, lum, view, region)
        coords, lum, view, region = bridge_face(coords, lum, view, region)
        balance_muzzle(coords, lum, view, region)
    straighten_posts(coords, lum, view, region)
    register_wheel(name, coords, lum, view, region, images)
    blob = bytearray(view.tobytes())
    blob.extend(bytes(-len(blob) % 4))
    rows = []
    stamps = [(trial, b) for trial in clip['trials'] for b in BINS]
    for (trial, b), points, light in zip(stamps, coords, lum):
        q = np.rint(points/scale).astype('<i2')
        rows.append(dict(trial=trial, bin=b, xyz_offset=len(blob), lum_offset=len(blob)+q.nbytes,
                         cams=[]))
        blob.extend(q.tobytes() + light.tobytes())
        blob.extend(bytes(-len(blob) % 4))
    meta = dict(session=name.replace('_', '-'), source_session=clip['session'],
                file=f'static/data/{name}.bin', version=16, n_points=len(view),
                rig_start=int((region < 2).sum()), wheel_start=int((region < 3).sum()),
                scale=scale, frames=rows)
    (out / f'data/{name}.bin').write_bytes(blob)
    (out / f'data/{name}.json').write_text(json.dumps(meta, separators=(',', ':'))+'\n')
    print(len(view), meta['rig_start'], meta['wheel_start'], coords.reshape(-1, 3).min(0),
          coords.reshape(-1, 3).max(0))


def main():
    """Decode the trials unless only packing, then export both clips."""
    if '--body-only' in sys.argv:
        # Reuse the two decoded views without a fixed head or seam overlays.
        pack('dec_body', CLIPS['teaser_spikes'])
        return
    for name, clip in CLIPS.items():
        if '--pack' not in sys.argv:
            for trial in clip['trials']:
                decode(clip, trial)
        pack(name, clip)


if __name__ == '__main__':
    main()
