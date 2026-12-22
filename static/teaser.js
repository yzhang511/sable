/* Teaser: real recorded spikes and predicted rates share a clock. Both behavior panels
 * independently illustrate the mapping with the same stabilized reconstruction clip
 * from mouse A. The clip is not trial-aligned or generated from the displayed spikes.
 * Neural data covers 64 neurons over 12 held-out test trials of the same session, exported by
 * tools/build_teaser_neural.py. Rasters and rates are colored and grouped by brain area.
 */
(function () {
  'use strict';
  var fig = document.getElementById('loop');
  var Cloud = window.SableCloud;
  if (!fig || !Cloud) return;
  var status = document.getElementById('loop-status');
  var playBtn = document.getElementById('loop-play');
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var SEG = 0.3;          // s per reconstructed frame of the clip (slowed down)
  var WINDOW = 4;         // s of activity visible in the raster
  var FLASH = 0.25;       // s a spike stays lit after the playhead
  var FADE_FRAC = 0.3;    // leftmost fraction of the raster that fades out
  var NEURAL_URL = 'static/data/neural_4b00df29.json?v=3';
  var COL = { bg: '#07080b', head: '#ececf1' };
  // one color per brain area, in the order of the clip's `areas`
  var AREA_COL = ['#b9a6ff', '#f08bb4', '#5b9bf0', '#7fd3c4', '#e6c65a', '#f6a862'];
  var GROUP_GAP = 4;      // px between brain-area groups in the rasters

  var CLIP_URL = 'static/data/teaser_clip.json?v=2';
  // Right-camera 3D points, seen from beside the right camera and slightly
  // below, where the head, eye, front paw and wheel read best; soft = depth fog + edge shading
  var YAW = 0.88, PITCH = -0.22;
  var SWAY = 0.12, SWAY_PERIOD = 14;   // small slow sway around that view, for depth (parallax)
  var cloudOpts = { interactive: false, spin: false, yaw: YAW, pitch: PITCH, zoom: 2.06, soft: true };
  // The two predictions disagree at the muzzle. Keep the clearer right-camera
  // surface and use one fixed crop in reference-frame screen coordinates for
  // this clip. Pixel indices persist across frames, so the mask never flickers.
  function stabilizeClip(raw) {
    var scale = raw.meta.scale, ref = raw.frames[0].xyz, points = [];
    var cy = Math.cos(YAW), sy = Math.sin(YAW), cp = Math.cos(PITCH), sp = Math.sin(PITCH);
    for (var i = 0; i < raw.n; i++) {
      if (raw.viewId[i] !== 1) continue;
      var j = 3 * i, x = ref[j] * scale, y = ref[j + 1] * scale, z = ref[j + 2] * scale;
      var depth = z * cy - x * sy;
      var magnification = 370 / (3.4 - depth * cp - y * sp);
      var u = (x * cy + z * sy) * magnification;
      var v = (depth * sp - y * cp) * magnification;
      // Exclude the vertical support, upper clamp, spout and floor.
      if (u < -27 || u > 82 || v < -38 || v > 88 ||
          (v < -12 - Math.max(0, Math.min(23, (u - 9) * 1.15, (72 - u) * 1.25))) || (u > 53 && v > 18)) continue;
      // Anchor the head-fixed region, tapering to full motion at the paws.
      var weight = Math.max(0, Math.min(1, (v - 8) / 38));
      points.push({ index: i, motion: weight * weight * (3 - 2 * weight) });
    }
    var frames = raw.frames.map(function (frame) {
      var xyz = new Float32Array(points.length * 3), lum = new Uint8Array(points.length);
      points.forEach(function (point, k) {
        var i = point.index, w = point.motion;
        for (var axis = 0; axis < 3; axis++) {
          var j = 3 * i + axis;
          xyz[3 * k + axis] = ref[j] + w * (frame.xyz[j] - ref[j]);
        }
        // Recenter the cropped cloud and lift detail in dark fur.
        xyz[3 * k] -= 0.14 / scale;
        xyz[3 * k + 1] += 0.20 / scale;
        xyz[3 * k + 2] -= 0.17 / scale;
        var base = raw.frames[0].lum[i];
        var value = base + w * (frame.lum[i] - base);
        lum[k] = value < 16 ? 0 : 250 * Math.pow(value / 255, 0.58);
      });
      return { xyz: xyz, lum: lum };
    });
    return { meta: raw.meta, n: points.length, frames: frames, viewId: new Uint8Array(points.length).fill(1) };
  }

  var views = [
    new Cloud.View(document.getElementById('loop-cloud-dec'), cloudOpts),
    new Cloud.View(document.getElementById('loop-cloud-enc'), cloudOpts)
  ];
  var panels = [
    { cv: document.getElementById('loop-spikes'), kind: 'spikes', W: 0, H: 0 },
    { cv: document.getElementById('loop-rates'), kind: 'rates', W: 0, H: 0 }
  ];
  panels.forEach(function (p) { p.ctx = p.cv.getContext('2d'); });
  var data = null, nF = 0, D = 0, nBins = 0, fps = 60, trialSec = 1, neurons = [], areas = [];
  var playing = !reduce, clock = WINDOW, cloudClock = 0, swayClock = 0;

  /* ---------- real neural activity (static/data/neural_<session>.json) ---------- */
  var seed = 7;   // seeded jitter, so the raster is identical on every load
  function rand() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
  function b64(str) {
    var bin = atob(str), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function buildNeurons(clip) {
    var n = clip.n_neurons, counts = b64(clip.counts), pred = b64(clip.pred);
    nBins = counts.length / n; fps = clip.fps; trialSec = clip.trial_bins / fps; D = nBins / fps;
    neurons = []; areas = clip.areas;
    for (var c = 0; c < n; c++) {
      var nr = { spikes: [], pred: new Float32Array(nBins), area: clip.area[c], col: AREA_COL[clip.area[c] % AREA_COL.length] };
      for (var k = 0; k < nBins; k++) {
        nr.pred[k] = pred[k * n + c] / 255;
        // spikes are binned at 60 Hz: place each one at a random time inside its bin
        for (var m = 0; m < counts[k * n + c]; m++) nr.spikes.push((k + rand()) / fps);
      }
      nr.spikes.sort(function (x, y) { return x - y; });
      neurons.push(nr);
    }
    buildLegends();
  }
  // legend under each neural panel: brain area colors, with the number of neurons shown
  function buildLegends() {
    Array.prototype.slice.call(fig.querySelectorAll('.loop-legend')).forEach(function (el) {
      el.textContent = '';
      areas.forEach(function (a, i) {
        var nShown = neurons.filter(function (nr) { return nr.area === i; }).length;
        if (!nShown) return;
        var item = document.createElement('span'), key = document.createElement('i');
        key.style.background = AREA_COL[i % AREA_COL.length];
        item.appendChild(key);
        item.appendChild(document.createTextNode(a.label));
        item.title = nShown + ' neurons';
        el.appendChild(item);
      });
    });
  }
  // row positions: neurons grouped by brain area, with a small gap between groups
  function layout(H) {
    var nGroups = 1;
    for (var c = 1; c < neurons.length; c++) if (neurons[c].area !== neurons[c - 1].area) nGroups++;
    var rowH = (H - GROUP_GAP * (nGroups - 1)) / neurons.length, y = 0, ys = [];
    neurons.forEach(function (nr, c) {
      if (c && nr.area !== neurons[c - 1].area) y += GROUP_GAP;
      ys.push(y); y += rowH;
    });
    return { rowH: rowH, ys: ys };
  }
  function wrap(t) { return ((t % D) + D) % D; }
  function predAt(nr, t) {
    var x = wrap(t) * fps - 0.5, k = Math.floor(x), u = x - k;
    var a = nr.pred[(k + nBins) % nBins], b = nr.pred[(k + 1) % nBins];
    return a + (b - a) * u;
  }

  /* ---------- drawing ---------- */
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  function size(p) {
    var w = p.cv.clientWidth, h = p.cv.clientHeight;
    if (!w || !h || (w === p.W && h === p.H)) return;
    p.W = w; p.H = h; p.cv.width = Math.round(w * dpr); p.cv.height = Math.round(h * dpr);
  }
  function drawRaster(p, t) {
    var W = p.W, H = p.H;
    if (!W) return;
    var ctx = p.ctx, t0 = t - WINDOW, pxs = W / WINDOW, x0 = 0;
    var fadeAt = function (x) { var u = x / (W * FADE_FRAC); return u >= 1 ? 1 : u * u; };
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);
    var lay = layout(H), rowH = lay.rowH, tick = Math.max(1, rowH - 0.6);
    // trial boundaries: the clip joins separate 1-s test trials
    ctx.fillStyle = 'rgba(255,255,255,0.07)';
    for (var tb = Math.ceil(t0 / trialSec) * trialSec; tb < t; tb += trialSec) ctx.fillRect(Math.round((tb - t0) * pxs), 0, 1, H);
    var xOf = function (s) { return (s - t0) * pxs; };
    if (p.kind === 'spikes') {
      var lit = [];
      neurons.forEach(function (nr, c) {
        var y = lay.ys[c] + (rowH - tick) / 2;
        ctx.fillStyle = nr.col;
        for (var off = -D; off <= D; off += D) {
          var sp = nr.spikes;
          for (var i = 0; i < sp.length; i++) {
            var x = xOf(sp[i] + off);
            if (x < x0 || x > W) continue;
            var age = (W - x) / pxs;
            if (age <= FLASH) lit.push([x, y, (1 - age / FLASH) * (1 - age / FLASH), nr.col]);
            else { ctx.globalAlpha = fadeAt(x); ctx.fillRect(x, y, 1.25, tick); }
          }
        }
      });
      // spikes just passed by the playhead flash: a halo in the area color and a white core
      lit.forEach(function (l) {
        ctx.fillStyle = l[3]; ctx.globalAlpha = 0.55 * l[2]; ctx.fillRect(l[0] - 1.5 - 2 * l[2], l[1] - 1, 3 + 4 * l[2], tick + 2);
        ctx.fillStyle = COL.head; ctx.globalAlpha = 1; ctx.fillRect(l[0] - 0.5 * l[2], l[1], 1.25 + 1.5 * l[2], tick);
      });
    } else {
      // predicted firing rate per neuron as a heat strip in its area's color
      var step = 3;
      neurons.forEach(function (nr, c) {
        var y = lay.ys[c];
        ctx.fillStyle = nr.col;
        for (var x = x0; x < W; x += step) {
          var a = Math.max(0, Math.min(1, predAt(nr, t0 + x / pxs)));
          if (a < 0.04) continue;
          ctx.globalAlpha = a * fadeAt(x);
          ctx.fillRect(x, y, step + 0.5, Math.max(1, rowH - 0.4));
        }
      });
    }
    ctx.globalAlpha = 1;
    // playhead at the right edge
    var g = ctx.createLinearGradient(W - 28, 0, W, 0);
    g.addColorStop(0, 'rgba(236,236,241,0)'); g.addColorStop(1, 'rgba(236,236,241,0.10)');
    ctx.fillStyle = g; ctx.fillRect(W - 28, 0, 28, H);
    ctx.fillStyle = COL.head; ctx.globalAlpha = 0.9; ctx.fillRect(W - 1.5, 0, 1.5, H); ctx.globalAlpha = 1;
  }
  function drawAll(t) {
    panels.forEach(function (p) { size(p); drawRaster(p, t); });
    // the cloud loops on its own clock; it is not matched to these trials
    // the clip plays forward then backward, so the loop has no jump
    var x = cloudClock / SEG % (2 * (nF - 1));
    if (x > nF - 1) x = 2 * (nF - 1) - x;
    if (x < 1) x = x * x * (2 - x);
    if (x > nF - 2) {
      var end = nF - 1 - x;
      x = nF - 1 - end * end * (2 - end);
    }
    var k = Math.min(nF - 2, Math.floor(x)), u = x - k;
    var yaw = YAW + SWAY * Math.sin(2 * Math.PI * swayClock / SWAY_PERIOD);
    views.forEach(function (v) { v.yaw = yaw; v.setBlend(k, (k + 1) % nF, u); });
  }

  /* ---------- playback ---------- */
  function setPlaying(on) {
    playing = on; fig.classList.toggle('is-paused', !on);
    playBtn.setAttribute('aria-pressed', on); playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    if (on) kick();
  }
  playBtn.addEventListener('click', function () { setPlaying(!playing); });

  var visible = true, raf = 0, last = null;
  function frame(now) {
    raf = 0;
    if (!playing || !visible || document.hidden) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    clock += dt; if (clock > D + WINDOW) clock -= D;
    cloudClock = (cloudClock + dt) % (2 * (nF - 1) * SEG);
    swayClock = (swayClock + dt) % SWAY_PERIOD;
    drawAll(clock);
    kick();
  }
  function kick() { if (!raf && data) raf = requestAnimationFrame(frame); }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) kick(); }, { threshold: 0.05 }).observe(fig);
  }
  document.addEventListener('visibilitychange', function () { if (!document.hidden) kick(); });
  if ('ResizeObserver' in window) {
    new ResizeObserver(function () { if (data) drawAll(clock); }).observe(fig);
  }

  var neuralP = fetch(NEURAL_URL).then(function (r) {
    if (!r.ok) throw new Error('neural clip ' + r.status);
    return r.json();
  });
  var clipP = fetch(CLIP_URL).then(function (r) {
    if (!r.ok) throw new Error('cloud clip ' + r.status);
    return r.json();
  }).then(Cloud.loadSession);
  Promise.all([clipP, neuralP]).then(function (res) {
    var d = stabilizeClip(res[0]);
    data = d; nF = d.frames.length;
    views.forEach(function (v) { v.setSession(d, 0); });
    buildNeurons(res[1]);
    status.hidden = true;
    drawAll(clock);
    setPlaying(playing);
  }).catch(function (err) {
    console.error(err);
    status.textContent = 'Could not load the reconstruction (serve the page over http).';
  });
})();
