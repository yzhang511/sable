"""Export a short clip of real IBL neural activity, labeled by brain area, for the teaser.

Reads the held-out-session encoding results (binned spike counts and encoder-predicted firing
rates, 60 Hz bins, 1-s test trials) and writes ``static/data/neural_<session>.json``:

- ``counts``: recorded spike counts per bin, uint8, shape (n_bins, n_neurons), base64.
- ``pred``: predicted firing rates per bin, each neuron stretched between its own 5th and 99.5th
  percentiles and quantized to uint8, same shape, base64.
- ``areas`` / ``area``: the displayed brain areas and each neuron's area index.

The encoding results do not store which spike-sorted cluster each neuron is, so this script
recovers it from the raw IBL spike sorting: it finds each test trial in the session by
cross-correlating the trial's summed population activity with the whole recording, bins every
cluster in those windows, and matches each neuron to the cluster whose counts are identical.
Brain areas come from the clusters' channel locations (Allen CCF 2017, Beryl mapping).

Neurons are the best predicted in each area of ``AREAS`` (correlation between smoothed
predicted and recorded activity over all test trials, 2-25 Hz units), grouped by area and
sorted within an area by the peak time of their trial-averaged response. Trials are the
``N_TRIALS`` with the most predicted modulation in those neurons, in their original order.

Run with an environment that has numpy, pandas + pyarrow and iblatlas, e.g.::

    ~/miniconda3/envs/ibl-fm/bin/python tools/build_teaser_neural.py
"""

import argparse
import base64
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from iblatlas.regions import BrainRegions

logger = logging.getLogger('build_teaser_neural')

SESSION = '4b00df29-3769-43be-bb40-128b1cba6d35'
RESULTS = Path(
    '/work/nvme/bfsr/xdai3/project3d/plotting_nerips/figure4_encoding_3_sessions/'
    f'sable_frame/{SESSION}/encoding_results_frame_4b.npy',
)
ALF = Path(
    f'/work/hdd/bfsx/ttan5/brainwide_phase1/neural/raw_cache/{SESSION}/'
    'churchlandlab/Subjects/CSHL052/2020-02-21/001/alf',
)
SORTING = 'pykilosort/#2024-05-06#'
PROBES = ('probe00', 'probe01')
MODEL = 'cnn'
FPS = 60
N_TRIALS = 12
MIN_RATE_HZ = 2.0
MAX_RATE_HZ = 25.0
SMOOTH_BINS = 5
MIN_MATCH = 0.99
# displayed areas: key, label, Beryl acronyms, number of neurons shown
AREAS = (
    ('VPM', 'VPM', ('VPM',), 14),
    ('PO', 'PO', ('PO',), 10),
    ('LP', 'LP', ('LP',), 10),
    ('LGd', 'LGd', ('LGd',), 8),
    ('MG', 'MG', ('MG',), 10),
    ('HPF', 'Hippocampus', ('DG', 'CA1', 'CA3', 'SUB'), 12),
)


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Box-smooth along the time axis (axis 1) of a (trials, bins, neurons) array.

    Args:
        x: array of shape (trials, bins, neurons)
        width: box width in bins

    Returns:
        Smoothed array of the same shape.
    """
    kernel = np.ones(width) / width
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode='same'), 1, x)


def load_sorting(alf: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load spikes of all probes, with cluster indices made unique across probes.

    Args:
        alf: the session's alf directory

    Returns:
        Spike times (s), spike cluster indices, and the Allen region id of each cluster.
    """
    times, clusters, region_ids = [], [], []
    offset = 0
    for probe in PROBES:
        d = alf / probe / SORTING
        n = len(pd.read_parquet(d / 'clusters.metrics.pqt'))
        times.append(np.load(d / 'spikes.times.npy'))
        clusters.append(np.load(d / 'spikes.clusters.npy') + offset)
        loc = np.load(d / 'channels.brainLocationIds_ccf_2017.npy')
        region_ids.append(loc[np.load(d / 'clusters.channels.npy')])
        offset += n
    return np.concatenate(times), np.concatenate(clusters), np.concatenate(region_ids)


def match_clusters(gt: np.ndarray, times: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Recover which spike-sorted cluster each encoded neuron is.

    Args:
        gt: recorded counts from the encoding results, shape (trials, bins, neurons)
        times: spike times (s) of the whole session
        clusters: cluster index of each spike

    Returns:
        Cluster index of each neuron.

    Raises:
        ValueError: if any neuron has no cluster with (near-)identical counts.
    """
    n_trial, n_bin, _ = gt.shape
    n_cluster = int(clusters.max()) + 1
    idx_bin = (times * FPS).astype(int)
    n_total = int(idx_bin.max()) + 1
    pop = np.bincount(idx_bin, minlength=n_total).astype(float)
    # normalized cross-correlation of each trial's population trace with the session
    n_fft = 1 << int(np.ceil(np.log2(n_total + n_bin)))
    f_pop, f_pop2 = np.fft.rfft(pop, n_fft), np.fft.rfft(pop ** 2, n_fft)
    f_box = np.conj(np.fft.rfft(np.ones(n_bin), n_fft))
    s1 = np.fft.irfft(f_pop * f_box, n_fft)[:n_total - n_bin]
    s2 = np.fft.irfft(f_pop2 * f_box, n_fft)[:n_total - n_bin]
    var = np.maximum(s2 - s1 ** 2 / n_bin, 1e-9)
    starts = []
    for trial in gt.sum(axis=2):
        tz = trial - trial.mean()
        num = np.fft.irfft(f_pop * np.conj(np.fft.rfft(tz, n_fft)), n_fft)[:n_total - n_bin]
        starts.append(int(np.argmax(num / np.sqrt(var * (tz ** 2).sum()))))
    # bin every cluster in the recovered windows and compare with each neuron's counts
    window = (np.asarray(starts)[:, None] + np.arange(n_bin)[None]).ravel()
    lut = -np.ones(n_total, int)
    lut[window] = np.arange(len(window))
    keep = lut[idx_bin] >= 0
    binned = np.zeros((len(window), n_cluster))
    np.add.at(binned, (lut[idx_bin[keep]], clusters[keep]), 1)
    counts = gt.reshape(n_trial * n_bin, -1)
    equal = np.stack([(counts[:, [j]] == binned).mean(0) for j in range(counts.shape[1])])
    idx_cluster, score = equal.argmax(1), equal.max(1)
    if score.min() < MIN_MATCH or len(np.unique(idx_cluster)) != len(idx_cluster):
        raise ValueError(f'cluster match failed: worst {score.min():.3f}, '
                         f'{len(np.unique(idx_cluster))} unique of {len(idx_cluster)}')
    logger.info(f'matched {len(idx_cluster)} neurons to clusters (worst bin agreement '
                f'{score.min():.4f})')
    return idx_cluster


def select(
    gt: np.ndarray,
    pred: np.ndarray,
    area: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the displayed neurons (grouped by area) and trials.

    Args:
        gt: recorded counts, shape (trials, bins, neurons)
        pred: predicted rates, same shape
        area: index into ``AREAS`` of each neuron, -1 for other areas

    Returns:
        Indices of the selected neurons (display order) and trials (original order).
    """
    rate_hz = gt.mean(axis=(0, 1)) * FPS
    g = smooth(gt, SMOOTH_BINS).reshape(-1, gt.shape[2])
    p = smooth(pred, SMOOTH_BINS).reshape(-1, gt.shape[2])
    g = (g - g.mean(0)) / (g.std(0) + 1e-9)
    p = (p - p.mean(0)) / (p.std(0) + 1e-9)
    corr = (g * p).mean(0)
    corr[(rate_hz < MIN_RATE_HZ) | (rate_hz > MAX_RATE_HZ)] = -np.inf
    psth = smooth(gt, SMOOTH_BINS).mean(0)
    groups = []
    for a, (key, _, _, n_show) in enumerate(AREAS):
        idx = np.flatnonzero((area == a) & np.isfinite(corr))
        idx = idx[np.argsort(corr[idx])[::-1][:n_show]]
        idx = idx[np.argsort(psth[:, idx].argmax(0), kind='stable')]
        logger.info(f'{key}: {len(idx)} neurons, median correlation {np.median(corr[idx]):.3f}')
        groups.append(idx)
    idx_neuron = np.concatenate(groups)
    modulation = pred[:, :, idx_neuron].std(axis=1).mean(axis=1)
    idx_trial = np.sort(np.argsort(modulation)[::-1][:N_TRIALS])
    return idx_neuron, idx_trial


def main() -> None:
    """Build the teaser neural clip."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, default=RESULTS, help='encoding results .npy')
    parser.add_argument('--alf', type=Path, default=ALF, help='session alf directory')
    parser.add_argument(
        '--out',
        type=Path,
        default=Path(__file__).resolve().parents[1] / 'static' / 'data',
        help='output directory',
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')

    res = np.load(args.results, allow_pickle=True).item()[SESSION][MODEL]
    gt, pred = np.asarray(res['gt']), np.asarray(res['pred'])
    logger.info(f'{args.results.name} [{MODEL}]: gt {gt.shape}, bps {float(res["bps"]):.4f}')

    times, clusters, region_ids = load_sorting(args.alf)
    idx_cluster = match_clusters(gt, times, clusters)
    beryl = BrainRegions().id2acronym(region_ids[idx_cluster], mapping='Beryl')
    area = np.full(len(beryl), -1)
    for a, (_, _, acronyms, _) in enumerate(AREAS):
        area[np.isin(beryl, acronyms)] = a
    idx_neuron, idx_trial = select(gt, pred, area)
    n = len(idx_neuron)

    counts = gt[idx_trial][:, :, idx_neuron].reshape(-1, n)
    rates = pred[idx_trial][:, :, idx_neuron].reshape(-1, n)
    lo, hi = np.percentile(rates, 5, axis=0), np.percentile(rates, 99.5, axis=0)
    rates = (rates - lo) / (hi - lo + 1e-9)
    out = {
        'source': f'IBL session {SESSION}, held-out test trials; predicted rates from the '
                  f'SABLE-frame {MODEL} encoder ({args.results.name}); areas from '
                  'clusters.channels + channels.brainLocationIds_ccf_2017 (Beryl)',
        'fps': FPS,
        'trial_bins': gt.shape[1],
        'n_trials': int(len(idx_trial)),
        'n_neurons': n,
        'areas': [{'key': key, 'label': label} for key, label, _, _ in AREAS],
        'area': area[idx_neuron].tolist(),
        'acronym': beryl[idx_neuron].tolist(),
        'trials': idx_trial.tolist(),
        'neurons': idx_neuron.tolist(),
        'counts': base64.b64encode(np.clip(counts, 0, 255).astype(np.uint8).tobytes()).decode(),
        'pred': base64.b64encode(
            np.clip(np.round(rates * 255), 0, 255).astype(np.uint8).tobytes(),
        ).decode(),
    }
    path = args.out / f'neural_{SESSION[:8]}.json'
    path.write_text(json.dumps(out))
    logger.info(f'wrote {path} ({path.stat().st_size / 1024:.0f} KB): '
                f'{len(idx_trial)} trials x {gt.shape[1]} bins x {n} neurons, '
                f'{int(counts.sum())} spikes')


if __name__ == '__main__':
    main()
