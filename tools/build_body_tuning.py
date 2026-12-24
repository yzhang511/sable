"""Build the data of the "neurons tuned to body parts" panel for Mouse A.

Every neuron is fitted with a ridge model on the tracked movement of all body parts at once.
Its tuning to one part is the drop in held-out R2 when that part is removed, so movement shared
between parts is not credited to any of them. A part counts only if the drop exceeds that of
every circular shift of the part against the spikes. The scatter plot is a PCA of these tuning
profiles, not of raw activity.

Writes ``static/data/body_tuning.json``. Run with an environment that has numpy, scipy, pandas
and pyarrow, for example ``OPENBLAS_NUM_THREADS=4 python tools/build_body_tuning.py``.
"""

import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger('build_body_tuning')

DATA = Path(__file__).resolve().parents[1] / 'static' / 'data'
ALF = Path(
    '/work/hdd/bfsx/ttan5/brainwide_phase1/neural/raw_cache/4b00df29-3769-43be-bb40-128b1cba6d35/'
    'churchlandlab/Subjects/CSHL052/2020-02-21/001/alf',
)
# session times of the four clip trials (test trials 0, 7, 36, 10), found by cross-correlating
# their population activity with the whole session (r >= 0.996)
CLIP_STARTS = (330.0, 603.0, 1074.0, 1299.0)
BIN = 0.05
CLIP_BINS = 20
MIN_RATE_HZ = 1.0
N_FOLDS = 5
BLOCK_SECONDS = 30
RIDGE = 300.0
LAGS = range(-4, 5, 2)
N_SHIFTS = 30
MIN_DROP = 0.003
MIN_Z = 5.0
# share of a neuron's tuning that its best part must hold to be drawn as part-selective
MIN_SHARE = 0.5
# pupil is fitted with the others but not shown: few neurons, and it is still during the clip
SHOWN = ('paws', 'tongue', 'whiskers', 'nose')
NOSE_TIP = np.array([0.068, 0.216, 0.426])


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardize the columns of an array.

    Args:
        x: Array of shape (time, columns).

    Returns:
        Contiguous float32 array with zero mean and unit variance per column.
    """
    return np.ascontiguousarray((x - x.mean(0)) / (x.std(0) + 1e-9), dtype=np.float32)


def find(pattern: str) -> Path:
    """Return the first session file that matches a pattern.

    Args:
        pattern: Glob pattern relative to the session folder.

    Returns:
        Path of the match.

    Raises:
        FileNotFoundError: If nothing matches.
    """
    matches = sorted(ALF.glob(pattern))
    if not matches:
        raise FileNotFoundError(f'{pattern} not found in {ALF}')
    return matches[0]


def load_movement(centers: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load the tracked movement of every body part.

    Both cameras label the paw nearest to them ``paw_r``.

    Args:
        centers: Bin centers in session time.

    Returns:
        Model features (time, features) and one display trace per part.
    """
    paws, nose, whiskers, pupil, tongue = [], [], [], [], []
    speed, sniff = [], []
    for camera in ('left', 'right'):
        times = np.load(find(f'*/_ibl_{camera}Camera.times.npy'))
        pose = pd.read_parquet(find(f'**/_ibl_{camera}Camera.lightningPose.pqt'))
        features = pd.read_parquet(find(f'*/_ibl_{camera}Camera.features.pqt'))
        energy = np.load(find(f'*/{camera}Camera.ROIMotionEnergy.npy')).ravel()

        def resample(values: np.ndarray) -> np.ndarray:
            """Interpolate one camera signal onto the bins, skipping missing samples."""
            count = min(len(values), len(times))
            values, stamps = np.asarray(values[:count], float), times[:count]
            valid = np.isfinite(values)
            return np.interp(centers, stamps[valid], values[valid])

        def track(name: str) -> list[np.ndarray]:
            """Return the confident x and y position of one keypoint."""
            sure = pose[f'{name}_likelihood'] >= 0.9
            return [resample(pose[f'{name}_{axis}'].where(sure).values) for axis in 'xy']

        for name in ('paw_l', 'paw_r'):
            x, y = track(name)
            speed.append(np.log1p(np.hypot(np.gradient(x), np.gradient(y))))
            paws += [x, y, speed[-1]]
        x, y = track('nose_tip')
        nose += [x, y]
        sniff.append(np.hypot(x - np.median(x), y - np.median(y)))
        whiskers.append(np.log1p(resample(energy)))
        pupil.append(resample(features['pupilDiameter_smooth'].values))
        seen = pose[['tongue_end_l_likelihood', 'tongue_end_r_likelihood']].max(axis=1) > 0.9
        tongue.append(resample(seen.values))
    edges = np.append(centers - BIN / 2, centers[-1] + BIN / 2)
    licks = np.histogram(np.load(find('*/licks.times.npy')), edges)[0].astype(float)
    tongue.append(gaussian_filter1d(licks, 1))
    parts = {'paws': paws, 'tongue': tongue, 'whiskers': whiskers, 'nose': nose, 'pupil': pupil}
    lagged = {
        name: zscore(np.stack([np.roll(x, lag) for x in signals for lag in LAGS], axis=1))
        for name, signals in parts.items()
    }
    traces = {
        'paws': np.mean(speed, axis=0),
        'tongue': np.mean(tongue[:2], axis=0),
        'whiskers': np.mean(whiskers, axis=0),
        'nose': np.mean(sniff, axis=0),
    }
    return lagged, traces


def load_rates(edges: np.ndarray) -> np.ndarray:
    """Load smoothed firing rates of all units above the minimum rate.

    Args:
        edges: Bin edges in session time.

    Returns:
        Rates in Hz (time, neurons).
    """
    counts = []
    n_bins = len(edges) - 1
    for probe in ('probe00', 'probe01'):
        folder = find(f'{probe}/pykilosort/*')
        times = np.load(folder / 'spikes.times.npy')
        clusters = np.load(folder / 'spikes.clusters.npy').astype(int)
        bins = np.floor((times - edges[0]) / BIN).astype(int)
        inside = (bins >= 0) & (bins < n_bins)
        table = np.bincount(clusters[inside] * n_bins + bins[inside])
        table = np.pad(table, (0, -len(table) % n_bins)).reshape(-1, n_bins)
        counts.append(table[table.mean(1) / BIN > MIN_RATE_HZ])
    rates = gaussian_filter1d(np.concatenate(counts).astype(np.float32), 1, axis=1) / BIN
    return np.ascontiguousarray(rates.T)


class Encoder:
    """Cross-validated ridge regression that reuses its cross products."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        """Compute the cross products of every fold.

        Args:
            x: Standardized features (time, features).
            y: Standardized rates (time, neurons).
        """
        fold = np.arange(len(x)) // int(BLOCK_SECONDS / BIN) % N_FOLDS
        self.fold = fold
        self.order = np.argsort(fold, kind='stable')
        cuts = np.searchsorted(fold[self.order], np.arange(N_FOLDS + 1))
        self.folds = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        self.x, self.y = x[self.order], y[self.order]
        self.xx = [self.x[f].T @ self.x[f] for f in self.folds]
        self.xy = [self.x[f].T @ self.y[f] for f in self.folds]
        self.yy = np.stack([(self.y[f] ** 2).sum(0) for f in self.folds])

    def weights(self, xx: list, xy: list, idx: np.ndarray, k: int) -> np.ndarray:
        """Fit the features idx on every fold except k."""
        gram = (sum(xx) - xx[k])[np.ix_(idx, idx)].astype(float)
        gram[np.diag_indices(len(idx))] += RIDGE
        return cho_solve(cho_factor(gram), (sum(xy) - xy[k])[idx])

    def r2(
        self,
        idx: np.ndarray,
        xx: list | None = None,
        xy: list | None = None,
    ) -> np.ndarray:
        """Return the held-out R2 of each neuron with the features idx."""
        xx, xy = xx or self.xx, xy or self.xy
        error = 0
        for k in range(N_FOLDS):
            w = self.weights(xx, xy, idx, k)
            fit = xx[k][np.ix_(idx, idx)] @ w
            error = error + self.yy[k] - 2 * (w * xy[k][idx]).sum(0) + (w * fit).sum(0)
        return 1 - error / self.yy.sum(0)

    def r2_shifted(self, idx: np.ndarray, x: np.ndarray, shift: int) -> np.ndarray:
        """Return the held-out R2 after shifting the features idx in time."""
        moved = np.roll(x[:, idx], shift, axis=0)[self.order]
        xx, xy = [g.copy() for g in self.xx], [b.copy() for b in self.xy]
        for k, f in enumerate(self.folds):
            cross = self.x[f].T @ moved[f]
            cross[idx] = moved[f].T @ moved[f]
            xx[k][:, idx], xx[k][idx] = cross, cross.T
            xy[k][idx] = moved[f].T @ self.y[f]
        return self.r2(np.arange(x.shape[1]), xx, xy)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict every bin with the model that did not see its fold."""
        out = np.zeros((len(x), self.y.shape[1]), np.float32)
        for k in range(N_FOLDS):
            rows = self.fold == k
            out[rows] = x[rows] @ self.weights(self.xx, self.xy, np.arange(x.shape[1]), k)
        return out


def label_cloud() -> np.ndarray:
    """Assign the mouse points of the video clip to the clickable parts.

    Returns:
        One uint8 per point: 0 for none, otherwise 1 + the index in ``SHOWN``.
    """
    meta = json.loads((DATA / 'teaser_video.json').read_text())
    blob = (DATA / 'teaser_video.bin').read_bytes()
    count = meta['rig_start']
    lum = np.stack([np.frombuffer(blob, 'u1', count, f['lum_offset']) for f in meta['frames']])
    first = meta['frames'][0]['xyz_offset']
    xyz = np.frombuffer(blob, '<i2', 3 * count, first).reshape(-1, 3) * meta['scale']
    offset = xyz - NOSE_TIP
    labels = np.zeros(count, np.uint8)
    # whisker pads: one lobe on each side of the snout, behind the tip
    side = np.stack([np.abs(offset[:, 0]) - 0.15, offset[:, 1] + 0.03, offset[:, 2] + 0.12], 1)
    labels[(side ** 2).sum(1) < 0.105 ** 2] = 1 + SHOWN.index('whiskers')
    # the tongue comes out of the mouth, just below and behind the nose
    mouth = offset - [0, -0.16, -0.12]
    labels[(mouth / [0.1, 0.075, 0.12]) ** 2 @ np.ones(3) < 1] = 1 + SHOWN.index('tongue')
    tip = offset / [0.085, 0.085, 0.12]
    labels[(tip ** 2).sum(1) < 1] = 1 + SHOWN.index('nose')
    # paw samples are the only mouse points that come and go; the rest of a paw is bright fur
    moving = (lum < 16).any(0)
    bright = (np.median(lum, axis=0) > 85) & (xyz[:, 1] < -0.13)
    labels[moving | bright] = 1 + SHOWN.index('paws')
    logger.info(f'points per part {np.bincount(labels)}')
    return labels


def encode(values: np.ndarray) -> str:
    """Encode an array in the range 0 to 1 as base64 bytes."""
    scaled = np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
    return base64.b64encode(scaled.tobytes()).decode()


def main() -> None:
    """Fit the neurons and write the panel data."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    intervals = np.load(ALF / '_ibl_trials.intervals_bpod.npy')
    edges = np.arange(np.nanmin(intervals), np.nanmax(intervals), BIN)
    centers = edges[:-1] + BIN / 2
    movement, traces = load_movement(centers)
    rates = load_rates(edges)
    logger.info(f'loaded {rates.shape[1]} neurons, {len(rates)} bins')
    names = list(movement)
    ends = np.cumsum([movement[name].shape[1] for name in names])
    columns = [np.arange(b - movement[n].shape[1], b) for n, b in zip(names, ends)]
    # slow cosines absorb drift, so it is not credited to a body part
    phase = np.linspace(0, np.pi, len(centers))
    drift = zscore(np.stack([np.cos(k * phase) for k in range(1, 9)], axis=1))
    x = np.concatenate([*movement.values(), drift], axis=1)
    model = Encoder(x, zscore(rates))
    every = np.arange(x.shape[1])
    r2 = model.r2(every)
    without = [model.r2(np.setdiff1d(every, c)) for c in columns]
    drop = np.stack([r2 - w for w in without], axis=1)
    logger.info('fitted; running shifts')
    rng = np.random.default_rng(0)
    jobs = [
        (j, int(rng.integers(len(x) // 10, 9 * len(x) // 10)))
        for _ in range(N_SHIFTS) for j in range(len(names))
    ]
    with ThreadPoolExecutor(4) as pool:
        null = list(pool.map(
            lambda job: model.r2_shifted(columns[job[0]], x, job[1]) - without[job[0]], jobs,
        ))
    null = np.stack(null).reshape(N_SHIFTS, len(names), -1).transpose(0, 2, 1)
    z = (drop - null.mean(0)) / (null.std(0) + 1e-6)
    tuned = (drop > null.max(0)) & (z > MIN_Z) & (drop > MIN_DROP)

    keep = np.flatnonzero(tuned.any(1))
    strength = (np.clip(drop, 0, None) * tuned)[keep]
    best = strength.argmax(1)
    share = strength.max(1) / strength.sum(1)
    profile = np.sqrt(np.clip(drop[keep], 0, None))
    profile /= np.linalg.norm(profile, axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(profile - profile.mean(0), full_matrices=False)
    points = u[:, :3] * s[:3]
    points /= np.abs(points).max()
    group = np.where((share >= MIN_SHARE) & (best < len(SHOWN)), best, -1)
    counts = {name: int((group == j).sum()) for j, name in enumerate(SHOWN)}
    logger.info(f'{len(keep)} tuned, selective {counts}, PCA {(s ** 2 / (s ** 2).sum())[:3]}')

    clip = np.concatenate([
        np.searchsorted(centers, start) + np.arange(CLIP_BINS) for start in CLIP_STARTS
    ])
    predicted = model.predict(x)[:, keep] * rates[:, keep].std(0) + rates[:, keep].mean(0)
    recorded = rates[clip][:, keep]
    predicted = np.clip(predicted[clip], 0, None)
    peak = np.maximum(recorded.max(0), predicted.max(0)) + 1e-9
    moves = np.stack([traces[name] for name in SHOWN], axis=1)
    low, high = np.percentile(moves, [2, 99], axis=0)
    # the part's own share of tuning colors the mouse when a neuron is selected
    relative = strength[:, :len(SHOWN)] / strength.max(1, keepdims=True)
    out = {
        'parts': list(SHOWN),
        'bin': BIN,
        'trial_bins': CLIP_BINS,
        'n_bins': len(clip),
        'n_neurons': len(keep),
        'n_recorded': int(rates.shape[1]),
        'xyz': np.round(points, 3).tolist(),
        'group': group.tolist(),
        'drop': np.round(strength.max(1), 4).tolist(),
        'tuning': np.round(relative, 2).tolist(),
        'peak_hz': np.round(peak, 1).tolist(),
        'recorded': encode((recorded / peak).T),
        'predicted': encode((predicted / peak).T),
        'movement': encode(((moves[clip] - low) / (high - low)).T),
        'cloud_labels': base64.b64encode(label_cloud().tobytes()).decode(),
    }
    path = DATA / 'body_tuning.json'
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    logger.info(f'wrote {path.name}, {path.stat().st_size / 1e3:.0f} kB')


if __name__ == '__main__':
    main()
