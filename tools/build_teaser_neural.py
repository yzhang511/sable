"""Export a short clip of real IBL neural activity for the project-page teaser.

Reads the held-out-session encoding results (binned spike counts and encoder-predicted firing
rates, 60 Hz bins, 1-s test trials) and writes ``static/data/neural_<session>.json``:

- ``counts``: recorded spike counts per bin, uint8, shape (n_bins, n_neurons), base64.
- ``pred``: predicted firing rates per bin, each neuron stretched between its own 5th and 99.5th
  percentiles and quantized to uint8, same shape, base64.

Neurons are the ``N_NEURONS`` best predicted among those firing at 2-25 Hz (correlation between smoothed predicted and
recorded activity over all test trials), sorted by the peak time of their trial-averaged
response. Trials are the ``N_TRIALS`` with the most predicted modulation in those neurons, kept
in their original order and concatenated.

Run with an environment that has numpy, e.g.::

    python tools/build_teaser_neural.py
"""

import argparse
import base64
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger('build_teaser_neural')

SESSION = '4b00df29-3769-43be-bb40-128b1cba6d35'
RESULTS = Path(
    '/work/nvme/bfsr/xdai3/project3d/plotting_nerips/figure4_encoding_3_sessions/'
    f'sable_frame/{SESSION}/encoding_results_frame_4b.npy',
)
MODEL = 'cnn'
FPS = 60
N_NEURONS = 64
N_TRIALS = 12
MIN_RATE_HZ = 2.0
MAX_RATE_HZ = 25.0
SMOOTH_BINS = 5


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


def select(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pick the displayed neurons and trials.

    Args:
        gt: recorded counts, shape (trials, bins, neurons)
        pred: predicted rates, same shape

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
    idx_neuron = np.argsort(corr)[::-1][:N_NEURONS]
    logger.info(f'neuron correlation: median {np.median(corr[idx_neuron]):.3f}, '
                f'min {corr[idx_neuron].min():.3f}')
    # display order: peak time of the trial-averaged recorded response
    psth = smooth(gt[:, :, idx_neuron], SMOOTH_BINS).mean(0)
    idx_neuron = idx_neuron[np.argsort(psth.argmax(0), kind='stable')]
    modulation = pred[:, :, idx_neuron].std(axis=1).mean(axis=1)
    idx_trial = np.sort(np.argsort(modulation)[::-1][:N_TRIALS])
    return idx_neuron, idx_trial


def main() -> None:
    """Build the teaser neural clip."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, default=RESULTS, help='encoding results .npy')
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
    idx_neuron, idx_trial = select(gt, pred)

    counts = gt[idx_trial][:, :, idx_neuron].reshape(-1, N_NEURONS)
    rates = pred[idx_trial][:, :, idx_neuron].reshape(-1, N_NEURONS)
    lo, hi = np.percentile(rates, 5, axis=0), np.percentile(rates, 99.5, axis=0)
    rates = (rates - lo) / (hi - lo + 1e-9)
    out = {
        'source': f'IBL session {SESSION}, held-out test trials; predicted rates from the '
                  f'SABLE-frame {MODEL} encoder ({args.results.name})',
        'fps': FPS,
        'trial_bins': gt.shape[1],
        'n_trials': int(len(idx_trial)),
        'n_neurons': N_NEURONS,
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
                f'{len(idx_trial)} trials x {gt.shape[1]} bins x {N_NEURONS} neurons, '
                f'{int(counts.sum())} spikes')


if __name__ == '__main__':
    main()
