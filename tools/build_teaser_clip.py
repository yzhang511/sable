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


def refine_mouse(traj, lum, view_id, row, col):
    """Register the two muzzle patches and suppress transient depth errors."""
    ref = len(traj) // 2
    # Corresponding nose patches in this clip's two 320px camera images.
    tips = []
    for side, (x, y) in enumerate(((48, 89), (291, 96))):
        patch = ((view_id == side) & (abs(col - x) < 10) & (abs(row - y) < 10)
                 & (lum[ref] >= MIN_LUM))
        tips.append(np.median(traj[ref, patch], axis=0))
    # Taper the registration through the neck, leaving paw contacts alone.
    weight = np.clip((np.where(view_id == 0, 149, 166) - row) / 48, 0, 1)
    delta = np.mean(tips, axis=0) - np.asarray(tips)
    traj += weight[:, None] * delta[view_id]

    # Reject isolated floaters using neighboring pixels in the same view.
    # A point must have two nearby 3D samples within its image neighborhood.
    for frame, light in zip(traj, lum):
        grid = np.full((2, IMG_SIZE, IMG_SIZE, 3), np.inf)
        valid = light >= MIN_LUM
        grid[view_id[valid], row[valid], col[valid]] = frame[valid]
        support = np.zeros(len(light), dtype=int)
        for dy in range(-4, 5, 2):
            for dx in range(-4, 5, 2):
                other = grid[view_id, row + dy, col + dx]
                support += np.sum((frame - other) ** 2, axis=1) < 0.065 ** 2
        light[support < 3] = 0

    # Only average neighbors on the same surface. Never bridge a missing
    # observation or smooth across a large depth change at a paw boundary.
    valid = lum >= MIN_LUM
    linked = valid[1:] & valid[:-1] & (np.linalg.norm(np.diff(traj, axis=0), axis=2) < 0.12)
    isolated = valid[1:-1] & ~valid[:-2] & ~valid[2:]
    lum[1:-1][isolated] = 0
    for values in (traj, lum):
        original = values.copy()
        weights = linked[..., None] if values.ndim == 3 else linked
        values[:-1] += 0.25 * weights * (original[1:] - original[:-1])
        values[1:] += 0.25 * weights * (original[:-1] - original[1:])


def crown_samples(points, light, side):
    """Interpolate the occluded crown between the two fixed head outlines."""
    # Recover upper contours in overlapping slices along the muzzle axis.
    slices = np.arange(-0.55, 0.36, 0.04)
    contours = []
    for camera in (0, 1):
        edge = []
        for z in slices:
            select = ((side == camera) & (light >= MIN_LUM) &
                      (np.abs(points[:, 2] - z) < 0.052) & (points[:, 1] > -0.1))
            upper = select & (points[:, 1] >= np.percentile(points[select, 1], 85))
            edge.append(np.median(points[upper, :2], axis=0))
        contours.append(np.array(edge))

    # Keep the measured edges and use a lower profile under the flat plate.
    rng = np.random.default_rng(66)
    # Stratify the fill to avoid random clumps and gaps.
    u, z = np.meshgrid(np.arange(39), np.arange(32))
    u = (u.ravel() + rng.random(u.size)) / 39
    z = slices[0] + (z.ravel() + rng.random(z.size)) / 32 * np.ptp(slices)
    left, right = [np.column_stack([np.interp(z, slices, axis) for axis in edge.T])
                   for edge in contours]
    xy = left + (right - left) * u[:, None]
    # Flatten the center and let the visible forehead set the slope toward
    # the muzzle. Limit the rise at the back, where the outlines are widest.
    arch = 1 - np.abs(2 * u - 1) ** 3
    rise = np.interp(z, [-0.55, -0.32, -0.10, 0.06, 0.18, 0.33],
                     [0.103, 0.148, 0.166, 0.111, 0.055, 0.019])
    xy[:, 1] += rise * arch
    z += 0.022 * arch
    tone = np.median(light[(light >= MIN_LUM) & (points[:, 1] > 0.1)])
    return np.column_stack((xy, z)), np.full(len(z), tone), (u > 0.5).astype(np.uint8)


def chest_samples(points, light):
    """Bridge the short gap between the lower cheeks, above the moving paws."""
    rows = np.linspace(-0.47, -0.09, 13)
    edges = []
    for sign in (-1, 1):
        boundary = []
        for y in rows:
            valid = ((light >= MIN_LUM) & (np.abs(points[:, 1] - y) < 0.045)
                     & (sign * points[:, 0] > 0.12) & (sign * points[:, 0] < 0.4))
            band = points[valid]
            front = band[band[:, 2] >= np.percentile(band[:, 2], 70)]
            boundary.append(np.median(front[:, [0, 2]], axis=0))
        edges.append(np.array(boundary))
    rng = np.random.default_rng(71)
    u, y = np.meshgrid(np.arange(25), np.arange(21))
    u = (u.ravel() + rng.random(u.size)) / 25
    y = rows[0] + (y.ravel() + rng.random(y.size)) / 21 * np.ptp(rows)
    a, b = [np.column_stack([np.interp(y, rows, axis) for axis in edge.T])
            for edge in edges]
    xz = a + (b - a) * u[:, None]
    xz[:, 1] += 0.05 * 4 * u * (1 - u)
    return np.column_stack((xz[:, 0], y, xz[:, 1])), np.full(len(y), 28), (u < 0.5).astype(np.uint8)


def cheek_samples(points, light):
    """Interpolate sparse areas below the left eye in the registered clip."""
    patch = ((light >= MIN_LUM) & (points[:, 0] > -0.38) & (points[:, 0] < -0.02)
             & (points[:, 1] > -0.19) & (points[:, 1] < 0.21)
             & (points[:, 2] > -0.11) & (points[:, 2] < 0.32))
    surface, tone = points[patch], light[patch]
    # Sample the gap once on the fixed head, avoiding occupied cells and
    # leaving the eye above the patch untouched.
    rng = np.random.default_rng(119)
    y, x = np.mgrid[-0.135:0.155:0.017, -0.28:-0.065:0.017]
    grid = np.column_stack((x.ravel(), y.ravel()))
    grid += rng.uniform(-0.005, 0.005, grid.shape)
    filled = []
    for xy in grid:
        offsets = surface[:, :2] - xy
        distance = np.linalg.norm(offsets, axis=1)
        if distance.min() < 0.012:
            continue
        near = distance < 0.085
        local = offsets[near]
        if len(local) < 8 or not ((local.min(0) < 0) & (local.max(0) > 0)).all():
            continue
        # Fit depth to the local slope instead of flattening the cheek.
        design = np.column_stack((local, np.ones(len(local))))
        weights = np.exp(-0.5 * (distance[near] / 0.042) ** 2)
        plane = np.linalg.lstsq(design * weights[:, None], surface[near, 2] * weights, rcond=None)[0]
        filled.append((*xy, plane[2], np.median(tone[near])))
    values = np.asarray(filled).reshape(-1, 4)
    return values[:, :3], values[:, 3]


def crown_infill(crown, tone):
    """Fill sparse strips under the plate and join the crown to the forehead."""
    grid = crown.reshape(32, 39, 3)
    rng = np.random.default_rng(84)
    patches = []
    # Interpolate across both shoulders of the arch. The outer contour is
    # less densely sampled where the plate obscures the upper sides.
    for edge in (grid[:, :12], grid[:, :-13:-1]):
        a, b = edge[9:26, 0], edge[9:26, -1]
        t = (np.arange(12) + rng.random((len(a), 12))) / 12
        strip = a[:, None] + t[..., None] * (b - a)[:, None]
        strip[:, :, 1] += 0.021 * 4 * t * (1 - t)
        strip[:, :, 2] += rng.uniform(-0.012, 0.012, t.shape)
        patches.append(strip.reshape(-1, 3))

    # Span the opening between the last crown row and the visible muzzle.
    front = grid[-1, 6:-6]
    t = (np.arange(8) + rng.random((len(front), 8))) / 8
    patch = np.repeat(front[:, None], t.shape[1], axis=1)
    patch[:, :, 1] += (0.18 - front[:, 1, None]) * t
    patch[:, :, 2] += (0.36 - front[:, 2, None]) * t
    patch[:, :, 0] += rng.uniform(-0.007, 0.007, t.shape)
    patches.append(patch.reshape(-1, 3))
    # Continue the slope into the upper neck.
    rear = grid[0]
    t = (np.arange(7) + rng.random((len(rear), 7))) / 7
    back = np.repeat(rear[:, None], 7, axis=1)
    back[:, :, 2] -= 0.176 * t
    back[:, :, 1] -= 0.105 * t + 0.042 * t ** 2
    back[:, :, 0] *= 1 - 0.08 * t
    patches.append(back.reshape(-1, 3))
    xyz = np.vstack(patches)
    return xyz, np.full(len(xyz), np.median(tone)), (xyz[:, 0] < 0).astype(np.uint8)


def blend_crown_tones(points, light, fill, tones):
    """Match the fixed crown and forehead without changing point positions."""
    # Bright reflections next to the plate can saturate the rendered dots.
    # Feather the correction below the crown, preserving the eyes and muzzle.
    region = (points[:, 1] > -0.045) & (light >= MIN_LUM)
    head, values = points[region], light[region]
    strength = np.clip((head[:, 1] + 0.045) / 0.20, 0, 1)
    strength = strength**2 * (3 - 2 * strength)
    base = np.median(tones)
    matched = base + 10 * np.tanh((values - base) / 18)
    light[region] = values + strength * (matched - values)

    # Use nearby corrected fur tones on the fill, with a smooth return to
    # the median where the plate occludes all nearby observations.
    for start in range(0, len(fill), 128):
        block = fill[start:start + 128]
        distance2 = np.sum((block[:, None] - head) ** 2, axis=2)
        weights = np.exp(-distance2 / (2 * 0.065**2))
        tones[start:start + len(block)] = (weights @ light[region] + 5 * base) / (weights.sum(axis=1) + 5)


def rig_samples(scene, center, rot, scale):
    """Restore the plate and support pixels from the fixed reference GLB."""
    yy, xx = np.indices((IMG_SIZE, IMG_SIZE))
    plate_l = (xx >= 81) & (yy >= 13) & (yy < np.interp(xx, [81, 142, 169, 319], [32, 46, 57, 54]))
    plate_r = (xx <= 245) & (yy >= 20) & (yy < np.interp(xx, [0, 162, 192, 245], [76, 73, 48, 43]))
    post_l = (xx >= 277) & (yy >= 54)
    post_r = (xx >= 1) & (xx < 48) & (yy >= 76)
    mask = np.stack([plate_l | post_l, plate_r | post_r]).ravel()
    # Use the same sparse reference for registration, then recover additional
    # measured pixels where the original sample left gaps in the hardware.
    order = np.random.default_rng(68).random(mask.size)
    select = mask & (scene['lum'] > 9)
    reference = (scene['lum'][select] > 18) & (order[select] < 0.075)
    xyz = (scene['points'][select] - center) @ rot.T * scale
    tone = np.clip(scene['lum'][select] * 0.30, 17, 64)
    side = (np.flatnonzero(select) >= IMG_SIZE ** 2).astype(np.uint8)
    # The rigid plate should be level. Remove the slope of each camera's
    # top strip and anchor each upright to its median lateral position.
    post = np.stack([post_l, post_r]).ravel()[select]
    for camera in (0, 1):
        upright = post & (side == camera)
        bar = ~post & (side == camera)
        fit_post = upright & reference
        fit_bar = bar & reference
        for axis in (0, 2):
            slope, _ = np.polyfit(xyz[fit_post, 1], xyz[fit_post, axis], 1)
            xyz[upright, axis] -= slope * xyz[upright, 1]
        slope, intercept = np.polyfit(xyz[fit_bar, 2], xyz[fit_bar, 1], 1)
        xyz[bar, 1] += 0.39 - (slope * xyz[bar, 2] + intercept)
    keep = np.where(post, (xyz[:, 1] > -1.15) & (xyz[:, 1] < 0.39),
                    np.abs(xyz[:, 1] - 0.39) < 0.115)
    # Add one original sample per unoccupied 3D cell. Keep the sampling
    # fixed over time and avoid brightening already-dense parts of the rig.
    cells = np.floor(xyz / np.where(post, 0.032, 0.046)[:, None]).astype(int)
    candidates = np.flatnonzero(keep)
    priority = order[select][candidates] - reference[candidates].astype(float)
    ranked = candidates[np.argsort(priority)]
    _, first = np.unique(cells[ranked], axis=0, return_index=True)
    keep &= reference
    keep[ranked[first]] = True
    # Bridge only the short breaks where the plate occludes the top of
    # each post. Pair nearby edge samples on the same side of the rig.
    coords, tones, views = [xyz[keep]], [tone[keep]], [side[keep]]
    for camera in (0, 1):
        support = keep & (side == camera)
        top = np.flatnonzero(support & post & (xyz[:, 1] > 0.17))
        lip = np.flatnonzero(support & ~post & (xyz[:, 1] < 0.36))
        distance = np.linalg.norm(xyz[top, None] - xyz[lip], axis=2)
        near = lip[distance.argmin(axis=1)]
        gap = distance.min(axis=1)
        close = (gap < 0.32) & (gap > 0.07)
        a, b = top[close], near[close]
        for t in (0.25, 0.5, 0.75):
            coords.append((1 - t) * xyz[a] + t * xyz[b])
            tones.append((1 - t) * tone[a] + t * tone[b])
            views.append(side[a])
    return np.vstack(coords), np.concatenate(tones), np.concatenate(views)


def wheel_surface(scenes):
    """Register the two visible tire halves to a shared circular profile.

    The ellipse centers, projected radii and tread offsets are measured in
    Mouse A's 320px camera crops. Only the upper arc is in the recordings.
    """
    # Sample the tread and front face separately. Each side owns one half
    # of the arc, so the same rubber never appears as two crossing sheets.
    angle, depth = np.meshgrid(np.linspace(-1.38, 1.38, 102), np.linspace(0, 1, 22))
    # Fixed sub-cell offsets break up grid interference during camera motion.
    rng = np.random.default_rng(18)
    angle += rng.uniform(-0.012, 0.012, angle.shape)
    depth[1:-1] += rng.uniform(-0.021, 0.021, depth[1:-1].shape)
    tx, ty = np.sin(angle).ravel(), np.cos(angle).ravel()
    fy, fx = np.mgrid[0.20:1:0.031, -1:1:0.031]
    fx += rng.uniform(-0.014, 0.014, fx.shape)
    fy += rng.uniform(-0.014, 0.014, fy.shape)
    face = fx**2 + fy**2 < 0.99**2
    x = np.r_[tx, fx[face]]
    y = np.r_[ty, fy[face]]
    z = np.r_[depth.ravel(), np.zeros(face.sum())]
    right = x < 0
    # Inverse map the regularized wheel into the two source camera images.
    u = np.where(right, 222 + 77*x + 22*y - 90*z, 121 + 72*x - 22*y + 91*z)
    v = np.where(right, 373 - 170*y - 10*z, 350 - 164*y - 14*z)
    u, v = np.rint(u).astype(int), np.rint(v).astype(int)
    visible = (u >= 0) & (u < IMG_SIZE) & (v >= 0) & (v < IMG_SIZE)
    pixels = right * IMG_SIZE**2 + v * IMG_SIZE + u
    light = np.stack([scene['lum'][pixels[visible]] for scene in scenes])
    # Reject bright paw occlusions on the rubber. Keep the brighter hub.
    radius = np.hypot(x, y)[visible]
    rubber = radius > 0.63
    occluded = rubber & (light > 26)
    light = np.where(occluded, np.min(light, axis=0), light)
    keep = ~(occluded.all(axis=0))
    lum = np.clip(16 + 3.0 * light[:, keep], 16, 124)
    # Radius and axle placement in the registered clip's coordinates.
    xyz = np.column_stack((0.10 + 0.78*x, -1.38 + 0.78*y, -0.10 - 0.50*z))
    return xyz[visible][keep], lum, right[visible][keep].astype(np.uint8)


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
    # Follow the underside of the head plate in the two source images.
    # Keep the original framing and spend more samples on the face.
    left_view = indices < IMG_SIZE ** 2
    plate = np.where(left_view,
                     np.interp(x, [79, 95, 142, 169, 245], [34, 34, 50, 60, 57]),
                     np.interp(x, [65, 162, 192, 201, 246], [78, 74, 54, 67, 43]))
    face = np.where(left_view, (x < 149) & (y < 127), (x > 187) & (y < 146))
    rate = np.where(face, 0.55, 0.42)
    # Retain more original points through the shadowed cheek and neck.
    neck = np.where(left_view, (x > 129) & (x < 216), (x > 92) & (x < 206))
    shadow = neck & (y < np.where(left_view, 131, 145)) & (y >= plate + 3)
    # Recover dark fur below the plate without lifting the eyes or background.
    dark_fur = shadow & (ref['lum'][indices] >= 4)
    visible |= dark_fur
    lum[:, dark_fur] = np.maximum(lum[:, dark_fur], MIN_LUM + 2)
    rate = np.where(shadow, 0.63, rate)
    sample = visible & (y >= plate + 3) & (np.random.default_rng(42).random(indices.size) < rate)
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
    refine_mouse(traj, lum, view_id, row, col)
    crown, tone, sides = crown_samples(traj[len(scenes) // 2], lum[len(scenes) // 2], view_id)
    chest, chest_tone, chest_side = chest_samples(traj[len(scenes) // 2], lum[len(scenes) // 2])
    cheek, cheek_tone = cheek_samples(traj[len(scenes) // 2], lum[len(scenes) // 2])
    top, top_tone, top_side = crown_infill(crown, tone)
    ref_idx = len(scenes) // 2
    upper = np.vstack([crown, top])
    upper_tone = np.r_[tone, top_tone]
    blended = lum[ref_idx].copy()
    blend_crown_tones(traj[ref_idx], blended, upper, upper_tone)
    fixed = row < np.where(view_id == 0, 131, 145)
    adjust = fixed & (blended != lum[ref_idx])
    lum[:, adjust] = np.where(lum[:, adjust] >= MIN_LUM, blended[adjust], lum[:, adjust])
    tone, top_tone = np.split(upper_tone, [len(crown)])
    crown = np.vstack([crown, chest, cheek, top])
    tone = np.r_[tone, chest_tone, cheek_tone, top_tone]
    sides = np.r_[sides, chest_side, np.ones(len(cheek), dtype=np.uint8), top_side]
    rig, rig_light, rig_side = rig_samples(ref, center, rot, scale)
    rig_start = len(indices) + len(crown)
    crown = np.vstack([crown, rig])
    tone = np.r_[tone, rig_light]
    sides = np.r_[sides, rig_side]
    traj = np.concatenate((traj, np.broadcast_to(crown, (len(scenes), *crown.shape))), axis=1)
    lum = np.concatenate((lum, np.broadcast_to(tone, (len(scenes), len(tone)))), axis=1)
    view_id = np.concatenate((view_id, sides))
    wheel, wheel_lum, wheel_view = wheel_surface(scenes)
    traj = np.concatenate((traj, np.broadcast_to(wheel, (len(scenes), *wheel.shape))), axis=1)
    lum = np.concatenate((lum, wheel_lum), axis=1)
    view_id = np.concatenate((view_id, wheel_view))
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
        'session': 'teaser-clip', 'version': 23,
        'source_session': SESSION,
        'label': 'Mouse A',
        'file': 'static/data/teaser_clip.bin',
        'n_points': len(view_id),
        'rig_start': rig_start,
        'wheel_start': len(indices) + len(crown),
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
