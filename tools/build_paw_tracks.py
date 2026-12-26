"""Resample and match the existing 3D paw surfaces within each recorded trial."""
import base64
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

data = Path(__file__).resolve().parents[1] / 'static/data'
meta = json.loads((data / 'teaser_video.json').read_text())
blob = (data / 'teaser_video.bin').read_bytes()
labels = np.frombuffer(base64.b64decode(json.loads((data / 'body_tuning.json').read_text())['cloud_labels']), 'u1')
scale = meta['scale']


def surface(points, light, count):
    # Remove isolated specks. Fill only between near neighbours on the same paw.
    dist, ids = cKDTree(points).query(points, k=6)
    valid = dist[:, 3] < .055
    points, light = points[valid], light[valid]
    dist, ids = cKDTree(points).query(points, k=6)
    weights = np.exp(-(dist/.021)**2)
    weights /= weights.sum(1, keepdims=True)
    samples = np.column_stack((points, light))
    samples = .55*samples + .45*np.einsum('ij,ijk->ik', weights, samples[ids])
    a, b = np.where((dist > 0) & (dist < .048) & (ids > np.arange(len(points))[:, None]))
    candidates = np.vstack((samples, (samples[a]+samples[ids[a,b]])/2))
    # Farthest-point sampling gives each frame comparable coverage.
    selected = [np.argmin(candidates[:, 1])]
    gap = np.full(len(candidates), np.inf)
    for _ in range(count-1):
        delta = candidates[:, :3] - candidates[selected[-1], :3]
        gap = np.minimum(gap, np.einsum('ij,ij->i', delta, delta))
        selected.append(gap.argmax())
    return candidates[selected]


tracks = []
for label, count in [(1, 480), (2, 360)]:
    rows = []
    trial = None
    for f in meta['frames']:
        light = np.frombuffer(blob, 'u1', len(labels), f['lum_offset'])
        xyz = np.frombuffer(blob, '<i2', 3*len(labels), f['xyz_offset']).reshape(-1, 3)
        keep = (labels == label) & (light >= 16)
        if not keep.any():
            # The final right-paw observation is missing in trials 7 and 36.
            assert trial == f['trial']
            rows.append(rows[-1].copy())
            continue
        # When the right paw is occluded, the pixel mask can include a
        # detached patch on the far side of the wheel. Keep the near surface.
        if label == 2:
            indices = np.flatnonzero(keep)
            tree = cKDTree(xyz[indices]*scale)
            _, groups = connected_components(tree.sparse_distance_matrix(tree, .055))
            for group in np.unique(groups):
                ids = indices[groups == group]
                if np.mean(xyz[ids, 0])*scale > -.055 and np.median(xyz[indices, 0])*scale < -.15:
                    keep[ids] = False
        sample = surface(xyz[keep]*scale, light[keep], count)
        if trial == f['trial']:
            cost = cdist(rows[-1][:, :3], sample[:, :3], 'sqeuclidean')
            sample = sample[linear_sum_assignment(cost)[1]]
        rows.append(sample)
        trial = f['trial']
    smooth = np.stack(rows)
    for k in range(1, len(rows)-1):
        if meta['frames'][k-1]['trial'] == meta['frames'][k+1]['trial']:
            smooth[k] = .2*rows[k-1] + .6*rows[k] + .2*rows[k+1]
    smooth[:, :, :3] /= scale
    tracks.append(smooth)

packed = np.concatenate(tracks, axis=1)
assert np.max(np.abs(packed)) <= 32767
(data / 'paw_tracks.bin').write_bytes(np.rint(packed).astype('<i2').tobytes())
