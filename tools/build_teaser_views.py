"""Export the two input cameras, video reconstructions, and the published SABLE decoding example."""
from pathlib import Path

from PIL import Image

from build_assets import INFER_ROOT, crop_tile
from build_teaser_clip import RUN, SESSION


def build():
    images = Path(__file__).resolve().parents[1] / 'static' / 'images'
    pngs = sorted((INFER_ROOT / 'png' / SESSION).glob('*.png'))
    # Each row contains both cameras for the corresponding point-cloud frame.
    sheet = Image.new('L', (640, 320 * len(RUN)))
    renders = sheet.copy()
    for i, pair in enumerate(RUN):
        with Image.open(pngs[pair]) as frame:
            for col in range(2):
                sheet.paste(crop_tile(frame, 'target', col).convert('L'), (320 * col, 320 * i))
                renders.paste(crop_tile(frame, 'render', col).convert('L'), (320 * col, 320 * i))
    sheet.save(images / 'ibl' / 'teaser-inputs.webp', quality=90)
    renders.save(images / 'ibl' / 'teaser-renders.webp', quality=90)

    # Figure 3C, SABLE column only. The two rows are left and right views.
    with Image.open(images / 'paper' / 'fig3_decoded_frames.jpg') as figure:
        decoded = Image.new('L', (290, 145))
        for col, y in enumerate((305, 455)):
            decoded.paste(figure.crop((452, y, 597, y + 145)).convert('L'), (145 * col, 0))
        decoded.save(images / 'ibl' / 'teaser-decoded.webp', lossless=True)


if __name__ == '__main__':
    build()
