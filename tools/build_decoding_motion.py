"""Run from the site root after building teaser_spikes. Match the left camera by trial and bin."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

meta = json.loads(Path('static/data/teaser_spikes.json').read_text())
folder = (Path('/work/hdd/bfsr/xdai3/IBL_data/synchronized/extracted_frames/eval/leftCamera.video')
          / ('_iblrig_leftCamera.downsampled.' + meta['source_session']) / 'test')
frames = meta['frames']
images = Path('static/images/ibl')
observed = []
for f in frames:
    with Image.open(folder / f"interval{f['trial']}timebin{f['bin']}.png") as im:
        observed.append(np.array(im.convert('L').resize((320, 320))))
observed = np.stack(observed)
Image.fromarray(observed.reshape(-1, 320)).save(images / 'dec-recorded.webp', quality=93)
decoded = np.array(Image.open(images / 'teaser-spikes.webp').convert('L')).reshape(len(frames), 320, 640)

def motion(stack, x, y, size):
    crop = stack[:, y:y+size, x:x+size].astype(float)
    delta = np.abs(np.diff(crop, axis=0)).mean(axis=(1, 2))
    return [None] + [round(d, 2) if a['trial'] == b['trial'] else None
                     for d, a, b in zip(delta, frames, frames[1:])]

regions = {}
for name, box in dict(Paws=(57, 144, 124), Tongue=(6, 55, 82), Body=(0, 0, 320)).items():
    regions[name] = dict(box=box, recorded=motion(observed, *box), decoded=motion(decoded, *box))
Path('static/data/dec-motion.json').write_text(json.dumps(regions))
