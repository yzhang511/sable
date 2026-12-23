"""Export the recorded and predicted neural activity that belongs to the two teaser clips.

Both clips come from held-out one-second test trials, so each can be shown with the activity
of the same mouse at the same moment:

- decoding row: Mouse B, test trial 47, frames every 6th 60 Hz bin (``build_spike_clip.py``).
- encoding row: Mouse A, test trial 0, bins 10-19 (``build_teaser_clip.py``). The inference
  files number pairs differently from the trials, so the bins were found by matching the
  clip's left images to the extracted video frames; ``check_frames`` repeats that check.

Writes ``static/data/teaser_neural.json``. Counts and rates are uint8, base64, with shape
(bins, neurons). Rates are predicted by the SABLE-frame encoder, and each neuron is stretched
between its own 5th and 99.5th percentiles over the other test trials. The neurons shown are
the best predicted ones, also chosen on the other test trials only, so the displayed trial
does not influence which neurons appear.

Run with an environment that has numpy, scipy and Pillow.
"""

import base64
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger('build_teaser_neural')

RESULTS = Path(
    '/work/nvme/bfsr/xdai3/project3d/plotting_nerips/figure4_encoding_3_sessions/sable_frame',
)
FRAMES = Path('/work/hdd/bfsr/xdai3/IBL_data/synchronized/extracted_frames/eval/leftCamera.video')
STATIC = Path(__file__).resolve().parents[1] / 'static'
MODEL = 'cnn'
FPS = 60
N_NEURONS = 48
MIN_RATE_HZ = 4.0
MAX_RATE_HZ = 60.0
# window is the range of bins drawn; frames are the bins of the ten clip frames
CLIPS = {
    'decode': {
        'session': '781b35fd-e1f0-4d14-b2bb-95b7263082bb',
        'results': 'encoding_results_frame.npy',
        'trial': 47,
        'window': (0, 60),
        'frames': list(range(0, 60, 6)),
    },
    'encode': {
        'session': '4b00df29-3769-43be-bb40-128b1cba6d35',
        'results': 'encoding_results_frame_4b.npy',
        'trial': 0,
        'window': (0, 30),
        'frames': list(range(10, 20)),
    },
}


def check_frames(clip: dict) -> None:
    """Confirm that the encoding clip's images are the video frames of its trial and bins.

    Args:
        clip: Entry of ``CLIPS`` for the encoding row.

    Raises:
        ValueError: If any clip image matches a different time bin better.
    """
    with Image.open(STATIC / 'images' / 'ibl' / 'teaser-inputs.webp') as image:
        sheet = np.asarray(image.convert('L'))
    folder = FRAMES / f'_iblrig_leftCamera.downsampled.{clip["session"]}' / 'test'
    video = []
    for b in range(FPS):
        with Image.open(folder / f'interval{clip["trial"]}timebin{b}.png') as image:
            video.append(np.asarray(image.convert('L').resize((80, 80), Image.BOX), float))
    for i, b in enumerate(clip['frames']):
        tile = Image.fromarray(sheet[i * 320:(i + 1) * 320, :320]).resize((80, 80), Image.BOX)
        error = [np.abs(np.asarray(tile, float) - frame).mean() for frame in video]
        if int(np.argmin(error)) != b:
            raise ValueError(f'clip frame {i} matches bin {np.argmin(error)}, expected {b}')
    logger.info(f'encoding clip images match bins {clip["frames"][0]}-{clip["frames"][-1]}')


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
        JSON-ready dict with counts, rates and frame times.
    """
    session, trial = clip['session'], clip['trial']
    path = RESULTS / session / clip['results']
    res = np.load(path, allow_pickle=True).item()[session][MODEL]
    gt, pred = np.asarray(res['gt']), np.asarray(res['pred'])
    other = np.arange(len(gt)) != trial
    idx = select_neurons(gt[other], pred[other])
    low, high = np.percentile(pred[other][:, :, idx], [5, 99.5], axis=(0, 1))
    start, stop = clip['window']
    counts = np.clip(gt[trial, start:stop][:, idx], 0, 255).astype(np.uint8)
    rates = np.clip((pred[trial, start:stop][:, idx] - low) / (high - low + 1e-9), 0, 1)
    logger.info(f'{session[:8]} trial {trial}: {int(counts.sum())} spikes, {len(idx)} neurons')
    return {
        'session': session,
        'trial': trial,
        'n_neurons': len(idx),
        'n_bins': stop - start,
        'frames': [b - start for b in clip['frames']],
        'neurons': idx.tolist(),
        'counts': base64.b64encode(counts.tobytes()).decode(),
        'pred': base64.b64encode(np.round(rates * 255).astype(np.uint8).tobytes()).decode(),
    }


def main() -> None:
    """Build the teaser neural activity."""
    logging.basicConfig(level=logging.INFO, format='%(name)s: %(message)s')
    check_frames(CLIPS['encode'])
    out = {'fps': FPS, **{name: export(clip) for name, clip in CLIPS.items()}}
    (STATIC / 'data' / 'teaser_neural.json').write_text(json.dumps(out) + '\n')


if __name__ == '__main__':
    main()
