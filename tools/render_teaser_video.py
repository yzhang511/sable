"""Render the two-stage teaser from the site's IBL assets. Run with ffmpeg on PATH."""
import base64
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / 'static'
W, H, FPS = 1440, 600, 30
FONT = Path('/usr/share/fonts/dejavu-sans-fonts')
WHITE = (243, 245, 255)
VIOLET, GOLD = (187, 161, 255), (255, 177, 103)
BG = (9, 10, 17)
cv2.setNumThreads(1)


def ease(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def label(img, pos, text, color, size=21, anchor='mm'):
    font = ImageFont.truetype(str(FONT/'DejaVuSans-Bold.ttf'), size)
    ImageDraw.Draw(img).text(pos, text, fill=color, font=font, anchor=anchor)


def load(decode):
    name = 'spikes' if decode else 'video'
    path = ROOT/'data'/('teaser_'+name)
    meta = json.loads(path.with_suffix('.json').read_text())
    blob = path.with_suffix('.bin').read_bytes()
    n = meta['n_points']
    xyz = np.stack([np.frombuffer(blob, '<i2', 3*n, f['xyz_offset']).reshape(n, 3)
                    for f in meta['frames']])*meta['scale']
    lum = np.stack([np.frombuffer(blob, 'u1', n, f['lum_offset']) for f in meta['frames']]).astype(float)
    nose = path.with_name(path.name+'_nose.bin').read_bytes()
    version, count, k = np.frombuffer(nose, '<u4', 3)
    assert version == meta['version'] and count == n
    ids, depth, lateral = np.frombuffer(nose, '<i2', 3*k, 12).reshape(-1, 3).T
    xyz[:, ids, 0] += lateral*meta['scale']
    xyz[:, ids, 2] = depth*meta['scale']
    lum[:, ids] = np.maximum(16, lum[:, ids]-np.frombuffer(nose, 'u1', k, 12+6*k))
    sheet = Image.open(ROOT/'images'/'ibl'/f'teaser-{name}.webp').convert('RGB')
    rates = json.loads((ROOT/'data'/'teaser_neural.json').read_text())['decode' if decode else 'encode']
    values = np.frombuffer(base64.b64decode(rates['rates']), 'u1').reshape(-1, 48).T
    heat = cv2.applyColorMap(values.copy(), cv2.COLORMAP_MAGMA)[:, :, ::-1]
    return xyz, lum, meta, sheet, heat


def camera(draw, x, y, sign, color, phase, outgoing):
    # A wireframe viewing pyramid with a rectangular sensor and lens.
    def line(points, tint, width=2):
        draw.line([(x+sign*u, y+v) for u, v in points], fill=tint, width=width)
    dim = tuple(int(c*.44) for c in color)
    for v in (-48, 48):
        line([(-32, 0), (-119, v)], dim)
    line([(-119,-48), (-107,-39), (-107,39), (-119,48), (-119,-48)], color)
    line([(-29,-8), (-10,-19), (-10,19), (-29,8), (-29,-8)], color, 3)
    draw.rounded_rectangle((x-10,y-21,x+45,y+21) if sign==1 else (x-45,y-21,x+10,y+21),
                           radius=7, outline=color, width=3)
    line([(3,-21),(9,-30),(26,-30),(30,-21)], color, 3)
    for i in range(3):
        u = (phase+i/3)%1
        if not outgoing:
            u = 1-u
        a = 51+u*69
        line([(a,0),(a+10,0)],color,3)


def movie(decode):
    xyz, lum, meta, sheet, heat = load(decode)
    n = xyz.shape[1]
    rng = np.random.default_rng(21)
    # Keep neighborhoods together during assembly. Each point starts near
    # its final direction on a small rotating ball, with independent jitter.
    center = np.array([-.02, .22, .24])
    rest = np.median(xyz, axis=0)+center
    direction = rest/np.maximum(.01, np.linalg.norm(rest, axis=1, keepdims=True))
    scatter = direction + rng.normal(0, .82, (n, 3))
    scatter /= np.linalg.norm(scatter, axis=1, keepdims=True)
    scatter *= .85*rng.uniform(.001, 1, (n, 1))**(1/3)
    # Reveal the head first, then the paws, supports and wheel.
    order = np.clip((.68-rest[:, 1]) / 1.45, 0, 1)
    order[meta['rig_start']:] = .58+.42*order[meta['rig_start']:]
    starts = 1.85*order + rng.uniform(0, .76, n)
    duration = rng.uniform(1.02, 1.39, n)
    opacity = rng.uniform(.18, .94, n)
    accent = VIOLET if decode else GOLD
    sign = 1 if decode else -1
    cam_x = 1025 if decode else 415
    heat_x = 48 if decode else 1032
    image_x = 1155 if decode else 45
    title = 'Decoding' if decode else 'Encoding'
    title2 = 'From neural activity to behavior' if decode else 'From behavior to neural activity'
    base = Image.new('RGB',(W,H),BG)
    label(base,(46,44),title,accent,35,'lm')
    label(base,(280,44),title2,WHITE,27,'lm')
    ImageDraw.Draw(base).line((46,85,W-46,85),fill=(51,53,69),width=2)
    for frame in range(10*FPS):
        t = frame/FPS
        idx = int(t*10)%len(xyz)
        canvas = base.copy()
        forming = t-(.65 if decode else 2.5)
        mix = ease((forming-starts)/duration)
        activity = 1 if decode else ease((t-6.65)/.55)
        cameras = ease((t-(5.05 if decode else 1.25))/.65)
        views = ease((t-6.18)/.65) if decode else 1
        if activity:
            panel = Image.new('RGB',(360,342),BG)
            label(panel,(180,19),'Recorded activity' if decode else 'Predicted activity',accent,23)
            start = int(t*60)%240
            window = heat[:,np.arange(start-119,start+1)%240]
            strip = cv2.resize(window,(360,240),interpolation=cv2.INTER_NEAREST)
            strip[:, -2:] = WHITE
            panel.paste(Image.fromarray(strip),(0,58))
            label(panel,(0,323),'48 neurons',(179,182,203),16,'lm')
            label(panel,(360,323),'2 s',(179,182,203),16,'rm')
            canvas.paste(Image.blend(Image.new('RGB',panel.size,BG),panel,activity),(heat_x,160))
            draw = ImageDraw.Draw(canvas)
            for i in range(4):
                u = (t*1.4+i/4)%1
                x = (424 if decode else 916)+int(82*u)
                draw.line((x,333,x+8,333),fill=tuple(int(c*activity) for c in accent),width=3)
        if cameras:
            draw = ImageDraw.Draw(canvas)
            for y, color in [(212,VIOLET),(462,GOLD)]:
                tint = tuple(int(c*cameras) for c in color)
                camera(draw,cam_x,y,sign,tint,t*1.5,decode)
        if views:
            for side,color in enumerate((VIOLET,GOLD)):
                y = 105+250*side
                crop = sheet.crop((side*320,idx*320,side*320+320,idx*320+320))
                tile = Image.new('RGB',(240,235),BG)
                tile.paste(crop.resize((210,210),Image.Resampling.LANCZOS),(15,0))
                draw = ImageDraw.Draw(tile)
                draw.rectangle((14,0,225,210),outline=color,width=2)
                label(tile,(120,224),('Left' if side==0 else 'Right')+(' decoded view' if decode else ' input view'),color,16)
                canvas.paste(Image.blend(Image.new('RGB',tile.size,BG),tile,views),(image_x,y))
        # Move each particle along a curved path in world space before projection.
        visibility = ease((forming+.45)/.6)
        if visibility:
            turn = .62*np.sin(.77*t)-.37
            if not decode:
                turn = -turn
            target = xyz[idx]+center
            path = scatter*(1-mix[:,None])+target*mix[:,None]
            angle = turn + (1-mix)*(.65*forming-.75)
            x,y,z = path.T
            u = x*np.cos(angle)+z*np.sin(angle)
            depth = z*np.cos(angle)-x*np.sin(angle)
            scale = 758/(5.4-depth)
            px = (720+u*scale).astype(int)
            py = (334-(y+.19*depth)*scale).astype(int)
            value = np.clip(72+1.42*lum[idx]+55*depth,55,245)
            value[meta['rig_start']:] *= .62
            value[meta['wheel_start']:] *= .79
            active = (lum[idx]>=16) & (px>0)&(px<W-1)&(py>90)&(py<H-1)
            glow = np.zeros((H,W),np.uint8)
            # Fade scattered points as they approach the surface, then bring
            # out local texture as they arrive, preserving the final luminance.
            reveal = ease((mix-.32)/.68)
            bright = (value*reveal+(1-reveal)*opacity*(123+depth*52))*visibility
            np.maximum.at(glow,(py[active],px[active]),bright[active].astype('u1'))
            glow = cv2.dilate(glow,np.ones((2,2),np.uint8))
            tint = np.array(accent)*(1-mix.mean())+np.array(WHITE)*mix.mean()
            rgb = cv2.LUT(cv2.cvtColor(glow,cv2.COLOR_GRAY2RGB),
                          (np.arange(256)[:,None,None]*tint/255).astype('u1'))
            canvas = Image.fromarray(cv2.add(np.asarray(canvas),rgb))
            label(canvas,(720,558),'3D behavior',tuple(int(c*visibility) for c in WHITE),22)
        fade = min(ease((10-t)/.45),ease(t/.35) if not decode else 1)
        if fade<1:
            canvas = Image.blend(Image.new('RGB',canvas.size,BG),canvas,fade)
        yield canvas


if __name__ == '__main__':
    output = ROOT/'teaser.mp4'
    cmd = [os.environ.get('FFMPEG','ffmpeg'),'-loglevel','error','-y','-f','rawvideo',
           '-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-', '-threads','5',
           '-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for decode in (True, False):
            for i, image in enumerate(movie(decode)):
                if decode and i==240:
                    image.save(ROOT/'teaser-poster.webp',quality=94)
                encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video export failed')
    subprocess.run([cmd[0], '-loglevel', 'error', '-y', '-i', str(output), '-c:v', 'libvpx-vp9',
                    '-threads', '6', '-row-mt', '1', '-deadline', 'realtime', '-cpu-used', '5',
                    '-b:v', '0', '-crf', '26', str(output.with_suffix('.webm'))], check=True)
