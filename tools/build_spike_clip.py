"""Export paired Mouse B predictions from a held-out trial. Run in a scratch directory."""
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
    median_filter,
    minimum_filter,
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from gsplat.cuda import _torch_impl as gs

SESSION = '781b35fd-e1f0-4d14-b2bb-95b7263082bb'
ROOT = Path('/work/hdd/bfsr/xdai3/project3d/twoview3d_ckpts/beast_sable/'
            'ibl_pretrain_restricted_sessions/21047248/latents/img_tokens_compressed') / SESSION
EST = ROOT / 'img_tokens_compressed_estimated' / SESSION
MODEL = EST / 'finetuned_decoder_1e-4'
TRIAL = 47   # clearest paw movement of 12 rendered, shortlisted from 240 held-out trials
BINS = range(0, 60, 6)
MIDLINE = 0.02   # lateral position of the snout in viewer coordinates


@njit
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


def render(xyz, g, poses, intr):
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
        views.append(composite(depth[i].argsort().numpy(), xy[i].numpy(), conic[i].numpy(),
                               radii[i].numpy(), opacity.numpy(), gray.numpy()))
    return np.clip(np.stack(views)*255, 0, 255).astype('uint8')


@torch.inference_mode()
def decode():
    saved = np.load(EST / 'test' / f'img_tokens_estimated_neuraltrial{TRIAL:04}.npz')
    meta = json.loads(saved['meta_json'].item())
    assert meta['split'] == 'test' and not meta['mean_baseline'] and meta['trial_row_in_split'] == TRIAL
    cameras = np.load(ROOT / 'img_tokens_camera_parameters.npz')
    np.testing.assert_allclose(saved['trial_interval'], cameras['test_intervals'][TRIAL])
    metrics = np.load(MODEL / 'decode_saved_latents/psnr_ssim_metrics.npz')
    assert metrics['neural_trial_idx'][TRIAL] == TRIAL
    print('Saved test PSNR', metrics['psnr'][TRIAL].mean(), saved['trial_interval'])
    tokens = torch.from_numpy(saved['z'][0])
    weights = torch.load(MODEL / 'finetuned_decoder_best.ckpt', weights_only=True,
                         mmap=True, map_location='cpu')['state_dict']
    y, x = torch.meshgrid(torch.arange(320), torch.arange(320), indexing='ij')
    for t in BINS:
        def camera(key):
            return torch.from_numpy(cameras['test_'+key+'_out'][TRIAL, t]).float()

        # Sable.predict_frame_from_all_tokens, in pixel order for point sampling.
        norm = F.layer_norm(tokens[t], (768,), weights['image_token_decoder.0.weight'])
        raw = F.linear(norm, weights['image_token_decoder.1.weight'])
        g = raw.reshape(2, 20, 20, 16, 16, 59).permute(0, 1, 3, 2, 4, 5).reshape(-1, 59)
        pose = camera('c2w_input')
        fx, fy, cx, cy = (camera('fxfycxcy_input')*320).T[:, :, None, None]
        rays = torch.stack(((x+0.5-cx)/fx, (y+0.5-cy)/fy, torch.ones(2, 320, 320)), -1)
        rays = F.normalize(rays.reshape(2, -1, 3) @ pose[:, :3, :3].mT, dim=-1)
        depth = g[:, :3].mean(-1).sigmoid().reshape(2, -1, 1)*8
        xyz = (pose[:, None, :3, 3] + rays*depth).reshape(-1, 3)
        assert torch.isfinite(xyz).all()
        images = render(xyz, g, camera('c2w_target'), camera('fxfycxcy_target'))
        print(t, images.mean(), images.std())
        np.savez(f'frame{t}.npz', xyz=xyz.numpy(), pose=pose.numpy(), images=images)


def region_masks():
    """Label the head-fixed scene in each 320px view.

    Returns:
        Integer array (2, 320, 320): 0 unused, 1 mouse, 2 head plate and post, 3 wheel.
    """
    mouse = ([(62, 0), (165, 0), (165, 20), (205, 32), (210, 58), (256, 62), (252, 118),
              (232, 160), (205, 182), (160, 188), (125, 208), (92, 210), (60, 232), (56, 222),
              (76, 185), (80, 150), (72, 100), (40, 92), (24, 66)],
             [(60, 92), (60, 80), (130, 45), (160, 38), (165, 0), (232, 0), (270, 64), (260, 92),
              (230, 112), (216, 150), (216, 184), (180, 182), (150, 178), (145, 200), (120, 214),
              (70, 172)])
    rig = ([[(165, 0), (320, 0), (320, 62), (258, 64), (255, 58), (210, 56), (205, 32), (165, 20)],
            [(292, 62), (320, 62), (320, 320), (298, 320)]],
           [[(0, 0), (160, 0), (160, 38), (130, 45), (55, 45), (50, 98), (0, 98)],
            [(0, 98), (24, 98), (37, 320), (0, 320)]])
    wheel = ([(60, 232), (92, 206), (200, 186), (250, 235), (290, 320), (45, 320), (44, 270)],
             [(100, 215), (150, 178), (235, 198), (262, 208), (280, 245), (286, 320), (52, 320),
              (70, 260)])
    labels = []
    for side in range(2):
        image = Image.new('L', (320, 320))
        draw = ImageDraw.Draw(image)
        draw.polygon(wheel[side], fill=3)
        draw.polygon(mouse[side], fill=1)
        for polygon in rig[side]:
            draw.polygon(polygon, fill=2)
        labels.append(np.asarray(image))
    return np.stack(labels)


def clean(xyz, poses, labels):
    """Denoise depth along each camera ray and remove camera drift and offset.

    Args:
        xyz: Predicted Gaussian centers (frames, 2, 320, 320, 3).
        poses: Camera-to-world input poses (frames, 2, 4, 4).
        labels: Scene regions from region_masks.

    Returns:
        Cleaned centers and a mask of samples on continuous surfaces.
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
    ref = len(xyz)//2
    rows = np.arange(320)[None, :, None]
    fixed = (labels == 2) | ((labels == 1) & (rows < 85))
    for side in range(2):
        for t in range(len(xyz)):
            use = fixed[side] & valid[t, side] & valid[ref, side]
            smooth[t, side] *= np.median(smooth[ref, side][use]/smooth[t, side][use])
    points = origin[ref]+rays[ref]*smooth[..., None]
    # the two predicted poses disagree slightly: shift each view as a rigid whole so
    # that both observations of the nose tip meet halfway
    tips = [np.median(points[ref, side, y-6:y+7, x-6:x+7].reshape(-1, 3), axis=0)
            for side, (x, y) in enumerate(((38, 66), (258, 68)))]
    middle = np.mean(tips, axis=0)
    print('nose offset between views', tips[1]-tips[0])
    for side in range(2):
        points[:, side] += middle-tips[side]
    return points, valid


def seam_edges(coords, lum, view):
    """Trace where each camera's half of the mouse ends at the midline.

    Args:
        coords: Viewer coordinates of the mouse samples (frames, points, 3).
        lum: Luminance, 0 where hidden (frames, points).
        view: Camera index of each sample.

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
                    & (np.abs(points[:, 0]-MIDLINE) < 0.16))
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


def join_halves(coords, lum, view, region):
    """Close the crease between the two camera halves, as in the video-derived clip.

    Each camera keeps its own side of the animal. The two edges are then eased together
    in depth, tapering to zero away from the midline and above the paws, and the strip
    left between them is interpolated.

    Args:
        coords: Viewer coordinates (frames, points, 3), edited in place.
        lum: Luminance (frames, points), edited in place.
        view: Camera index of each point.
        region: Scene region of each point, 1 for the mouse.

    Returns:
        Interpolated points (frames, fill, 3), their luminance and camera index.
    """
    side = np.where(view == 0, 1, -1)
    lum[(region != 2) & (side*(coords[..., 0]-MIDLINE) < -0.01)] = 0
    mouse = region == 1
    heights, edges = seam_edges(coords[:, mouse], lum[:, mouse], view[mouse])
    middle = edges[..., 1].mean(0)
    for camera in range(2):
        pick = mouse & (view == camera)
        x, y = coords[:, pick, 0], coords[:, pick, 1]
        near = np.clip(1-np.abs(x-MIDLINE)/0.24, 0, 1)
        near = near**2*(3-2*near)*np.clip((y+0.36)/0.12, 0, 1)
        coords[:, pick, 2] += near*np.interp(y, heights, middle-edges[camera, :, 1])

    # walk down the face at even arc length, so steep areas such as the chin get as many
    # samples as flat ones, and fit depth to the local slope of the decoded points
    points = np.median(coords, axis=0)
    real = mouse & ((lum > 0).mean(0) >= 0.7)
    band = points[real & (np.abs(points[:, 0]-MIDLINE) < 0.24) & (points[:, 1] > -0.42)]
    band = band[band[:, 2] > np.interp(band[:, 1], heights, middle)-0.16]
    rng = np.random.default_rng(47)
    dense = np.linspace(-0.30, 0.42, 400)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(dense), np.diff(np.interp(dense, heights, middle))))]
    rows = np.interp(np.arange(0, arc[-1], 0.0135), arc, dense)
    solid = cKDTree(points[real])
    fill = []
    for y in rows:
        for x in np.arange(MIDLINE-0.15, MIDLINE+0.15, 0.0135):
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
    camera = (fill[:, 0] < MIDLINE).astype(int)
    return np.repeat(fill[None], len(coords), axis=0), np.maximum(tones, 16), camera


def pack():
    """Clean and sample both decoded views, then quantize them for cloud.js."""
    out = Path(__file__).resolve().parents[1] / 'static'
    frames = [np.load(f'frame{t}.npz') for t in BINS]
    images = np.stack([f['images'] for f in frames])
    sheet = np.concatenate([np.hstack(im) for im in images])
    Image.fromarray(sheet).save(out / 'images/ibl/teaser-spikes.webp', quality=92)

    labels = region_masks()
    xyz = np.stack([f['xyz'] for f in frames]).reshape(-1, 2, 320, 320, 3)
    xyz, valid = clean(xyz, np.stack([f['pose'] for f in frames]), labels)

    # keep the same pixels over time, denser on the mouse, ordered mouse, rig, wheel
    # one random pixel per cell avoids visible scan lines
    rng = np.random.default_rng(12)
    grids = []
    for step in (3, 4):
        cells = np.arange(0, 320-step, step)
        row, col = np.meshgrid(cells, cells, indexing='ij')
        grid = np.zeros((2, 320, 320), bool)
        for side in range(2):
            grid[side, row+rng.integers(step, size=row.shape),
                 col+rng.integers(step, size=col.shape)] = True
        grids.append(grid)
    keep = np.where(labels == 1, *grids) & (labels > 0) & (valid.mean(0) >= 0.7)
    idx = np.flatnonzero(keep)
    region = labels.ravel()[idx]
    lum = images.reshape(len(frames), -1)[:, idx].astype(float)
    # light fur saturates the viewer's tone curve, so scale the mouse down
    lum[:, region == 1] *= 0.6
    # dark fur and tire are real surfaces: lift them to the viewer's visible minimum
    lum = np.maximum(lum, 16)
    lum[~valid.reshape(len(frames), -1)[:, idx]] = 0

    # a paw on the wheel is brighter than the tire: per frame, show it as mouse, not wheel
    rows = np.arange(320)[None, None, :, None]
    paw = (gaussian_filter(images.astype(float), (0, 0, 1.5, 1.5)) > 58) & (rows < 285)
    paw = (paw & (labels == 3)).reshape(len(frames), -1)
    lum[:, region == 3] *= ~paw[:, idx[region == 3]]
    fine = np.flatnonzero(grids[0].ravel() & paw.any(0))
    lum_paw = np.maximum(images.reshape(len(frames), -1)[:, fine], 60)*paw[:, fine]
    idx = np.concatenate([fine, idx])
    region = np.concatenate([np.ones(len(fine), int), region])
    lum = np.concatenate([lum_paw, lum], axis=1).astype('u1')
    order = np.argsort(region, kind='stable')
    idx, region, lum = idx[order], region[order], lum[:, order]

    # flip OpenCV y,z to the viewer convention
    flip = np.array([1, -1, -1])
    xyz = xyz.reshape(len(frames), -1, 3)[:, idx]*flip
    center = np.median(xyz[0, region == 1], axis=0)
    cameras = frames[0]['pose'][:, :3, 3]*flip
    z = (cameras-center).mean(0)
    z[1] = 0
    z /= np.linalg.norm(z)
    up = np.array([0, 1, 0])
    coords = (xyz-center) @ np.stack([np.cross(up, z), up, z]).T
    coords /= np.percentile(np.linalg.norm(coords[0], axis=-1), 95)
    view = (idx >= 320*320).astype('u1')
    fill, fill_lum, fill_view = join_halves(coords, lum, view, region)
    coords = np.concatenate([coords, fill], axis=1)
    lum = np.concatenate([lum, fill_lum.astype('u1')], axis=1)
    view = np.concatenate([view, fill_view.astype('u1')])
    region = np.concatenate([region, np.ones(len(fill_view), int)])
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
    blob = bytearray(view.tobytes())
    blob.extend(bytes(-len(blob) % 4))
    rows = []
    for t, points, light in zip(BINS, coords, lum):
        q = np.rint(points/scale).astype('<i2')
        rows.append(dict(bin=t, xyz_offset=len(blob), lum_offset=len(blob)+q.nbytes, cams=[]))
        blob.extend(q.tobytes() + light.tobytes())
        blob.extend(bytes(-len(blob) % 4))
    meta = dict(session='teaser-spikes', source_session=SESSION, test_trial=TRIAL,
                file='static/data/teaser_spikes.bin', version=5, n_points=len(view),
                rig_start=int((region < 2).sum()), wheel_start=int((region < 3).sum()),
                scale=scale, frames=rows)
    (out / 'data/teaser_spikes.bin').write_bytes(blob)
    (out / 'data/teaser_spikes.json').write_text(json.dumps(meta, separators=(',', ':'))+'\n')
    print(len(view), meta['rig_start'], meta['wheel_start'], coords.reshape(-1, 3).min(0),
          coords.reshape(-1, 3).max(0))


if __name__ == '__main__':
    if '--pack' not in sys.argv:
        decode()
    pack()
