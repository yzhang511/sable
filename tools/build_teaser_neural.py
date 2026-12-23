"""Export the recorded and predicted neural activity that belongs to the two teaser clips.

Each row of the teaser joins four held-out one-second test trials of one mouse, in the order
used by ``build_teaser_trials.py``, and shows the activity recorded in those same trials.

Writes ``static/data/teaser_neural.json``. Rates are uint8, base64, with shape (bins, neurons),
where the trials follow each other along the bins. The decode row shows recorded firing rates,
which are spike counts smoothed over time within each trial. The encode row shows the rates
predicted by the SABLE-frame encoder. Each neuron is stretched between its own 5th and 99.5th
percentiles over the other test trials. The neurons shown are the best predicted ones, also chosen on the
other test trials only, so the displayed trials do not influence which neurons appear.

Run with an environment that has numpy and scipy.
"""

import base64
import json
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger('build_teaser_neural')

RESULTS = Path(
    '/work/nvme/bfsr/xdai3/project3d/plotting_nerips/figure4_encoding_3_sessions/sable_frame',
)
STATIC = Path(__file__).resolve().parents[1] / 'static'
MODEL = 'cnn'
FPS = 60
N_NEURONS = 48
MIN_RATE_HZ = 4.0
MAX_RATE_HZ = 60.0
# width of the Gaussian that turns spike counts into firing rates, in bins (50 ms)
SMOOTH_BINS = 3
# trials are shown one after another, in the order used by build_teaser_trials.py
CLIPS = {
    'decode': {
        'source': 'recorded',
        'session': '781b35fd-e1f0-4d14-b2bb-95b7263082bb',
        'results': 'encoding_results_frame.npy',
        'trials': [47, 4, 45, 27],
    },
    'encode': {
        'source': 'predicted',
        'session': '4b00df29-3769-43be-bb40-128b1cba6d35',
        'results': 'encoding_results_frame_4b.npy',
        'trials': [0, 7, 36, 10],
    },
}


def select_neurons(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pick the best predicted neurons, ordered by the peak of their average response.

    Args:
        gt: Recorded counts of the trials used for selection (trials, bins, neurons).
        pred: Predicted rates, same shape.

    Returns:
        Indices of the selected neurons in display order.
    """
    rate_hz = gt.mean(axis=(0, 1)) * FPS
    idx = np.flatnonzero((rate_hz > MIN_RATE_HZ) & (rate_hz < MAX_RATE_HZ))
    g = gaussian_filter1d(gt[:, :, idx].astype(float), 2, axis=1).reshape(-1, len(idx))
    p = pred[:, :, idx].reshape(-1, len(idx))
    g = (g - g.mean(0)) / (g.std(0) + 1e-9)
    p = (p - p.mean(0)) / (p.std(0) + 1e-9)
    corr = (g * p).mean(0)
    best = np.argsort(-corr)[:N_NEURONS]
    logger.info(f'median correlation of the shown neurons {np.median(corr[best]):.2f}')
    idx = idx[best]
    peak = gaussian_filter1d(gt[:, :, idx].mean(0), 2, axis=0).argmax(0)
    return idx[np.argsort(peak, kind='stable')]


def export(clip: dict) -> dict:
    """Collect one clip's activity.

    Args:
        clip: Entry of ``CLIPS``.

    Returns:
        JSON-ready dict with the firing rates.
    """
    session, trials = clip['session'], clip['trials']
    path = RESULTS / session / clip['results']
    res = np.load(path, allow_pickle=True).item()[session][MODEL]
    gt, pred = np.asarray(res['gt']), np.asarray(res['pred'])
    other = ~np.isin(np.arange(len(gt)), trials)
    idx = select_neurons(gt[other], pred[other])
    if clip['source'] == 'recorded':
        # trials are not consecutive, so never smooth across their edges
        values = gaussian_filter1d(gt[:, :, idx].astype(float), SMOOTH_BINS, axis=1)
    else:
        values = pred[:, :, idx]
    low, high = np.percentile(values[other], [5, 99.5], axis=(0, 1))
    rates = np.concatenate([values[trial] for trial in trials])
    rates = np.clip((rates - low) / (high - low + 1e-9), 0, 1)
    logger.info(f'{session[:8]} trials {trials}: {clip["source"]} rates, {len(idx)} neurons')
    return {
        'session': session,
        'source': clip['source'],
        'trials': trials,
        'n_neurons': len(idx),
        'n_bins': len(rates),
        'trial_bins': gt.shape[1],
        'neurons': idx.tolist(),
        'rates': base64.b64encode(np.round(rates * 255).astype(np.uint8).tobytes()).decode(),
    }


def main() -> None:
    """Build the teaser neural activity."""
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    out = {'fps': FPS, **{name: export(clip) for name, clip in CLIPS.items()}}
    (STATIC / 'data' / 'teaser_neural.json').write_text(json.dumps(out) + '\n')


if __name__ == '__main__':
    main()
