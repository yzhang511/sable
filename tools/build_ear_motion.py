"""Measure the movement of the left ear of Mouse A from the raw left camera video.

The head bar hides most of the ear, but its lower edge stays in view and moves against still
fur. IBL does not track it, so this script measures it in a fixed window. The available video
holds the first 100,000 frames (27 minutes) of the session.

Writes one row per video frame (edge height, brightness, horizontal center, motion energy) to
``EAR_FILE``, which build_body_tuning.py reads. Run with an environment that has numpy and
imageio-ffmpeg.
"""

import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np

logger = logging.getLogger('build_ear_motion')

VIDEO = Path(
    '/work/hdd/bfsr/xdai3/IBL-2view/leftCamera.video/'
    '_iblrig_leftCamera.downsampled.4b00df29-3769-43be-bb40-128b1cba6d35.mp4',
)
EAR_FILE = Path('/u/yzhang39/sable/decoded_work/ear_motion_4b00df29.npy')
N_FRAMES = 100_000
N_SEGMENTS = 20
VIDEO_FPS = 60
# window around the visible ear edge in the 640x512 frame
WIDTH, HEIGHT, LEFT, TOP = 100, 40, 345, 112


def measure(start: int, stop: int) -> np.ndarray:
    """Measure the ear in a range of frames.

    Args:
        start: First frame.
        stop: Frame after the last one.

    Returns:
        Array of shape (frames, 4).

    Raises:
        RuntimeError: If the video ends early.
    """
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-threads', '1', '-filter_threads', '1',
        '-ss', f'{max(0, start / VIDEO_FPS - 0.004):.5f}', '-i', str(VIDEO),
        '-frames:v', str(stop - start),
        '-vf', f'scale=640:512,crop={WIDTH}:{HEIGHT}:{LEFT}:{TOP},format=gray',
        '-threads', '1', '-f', 'rawvideo', '-',
    ]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    ear = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float32)
    if len(ear) != stop - start:
        raise RuntimeError(f'expected {stop - start} frames from {start}, got {len(ear)}')
    weight = np.clip(ear - 60, 0, None)
    total = weight.sum((1, 2)) + 1e-6
    center = (weight.sum(1) * np.arange(WIDTH)).sum(1) / total
    # the ear is brighter than the fur below it, so its edge is where the brightness falls
    profile = ear[:, :, 25:80].mean(2)
    fall = np.clip(profile[:, :-1] - profile[:, 1:], 0, None)
    # the first rows hold the edge of the head bar
    fall[:, :12] = 0
    edge = (fall * np.arange(HEIGHT - 1)).sum(1) / (fall.sum(1) + 1e-6)
    energy = np.abs(np.diff(ear, axis=0, prepend=ear[:1])).mean((1, 2))
    return np.stack([edge, total / 1e4, center, energy], axis=1)


def main() -> None:
    """Measure the whole video."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    cuts = np.linspace(0, N_FRAMES, N_SEGMENTS + 1).astype(int)
    with ThreadPoolExecutor(5) as pool:
        motion = np.concatenate(list(pool.map(measure, cuts[:-1], cuts[1:])))
    np.save(EAR_FILE, motion.astype(np.float32))
    logger.info(f'{motion.shape} mean {motion.mean(0).round(2)} sd {motion.std(0).round(2)}')


if __name__ == '__main__':
    main()
