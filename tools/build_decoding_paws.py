"""Pack the recorded right-camera paw crop in the spike decoder's frame order."""
import json
from pathlib import Path

from PIL import Image

meta = json.loads(Path('static/data/teaser_spikes.json').read_text())
folder = (Path('/work/hdd/bfsr/xdai3/IBL_data/synchronized/extracted_frames/eval/rightCamera.video')
          / ('_iblrig_rightCamera.downsampled.' + meta['source_session']) / 'test')
x, y, size = 50, 114, 206
sheet = Image.new('L', (size, size * len(meta['frames'])))
for i, frame in enumerate(meta['frames']):
    path = folder / f"interval{frame['trial']}timebin{frame['bin']}.png"
    with Image.open(path) as image:
        view = image.convert('L').resize((320, 320))
        sheet.paste(view.crop((x, y, x + size, y + size)), (0, i * size))
sheet.save('static/images/ibl/dec-paws-right.webp', quality=93)
