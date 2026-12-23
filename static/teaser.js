/* The decoding row shows Mouse B and the encoding row Mouse A. Each row joins four held-out
 * one-second trials and plays them forward in real time. One clock drives the cloud, the camera
 * strip and the scrolling activity, where a pulsing line marks the current moment. The activity is
 * exported by tools/build_teaser_neural.py: 48 neurons per row, in 60 Hz bins.
 */
(function () {
  'use strict';
  var fig = document.getElementById('loop');
  var Cloud = window.SableCloud;
  if (!fig || !Cloud) return;
  var status = document.getElementById('loop-status');
  var playBtn = document.getElementById('loop-play');
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var SEG = 0.10;         // seconds per shared camera and cloud frame
  var NEURAL_URL = 'static/data/teaser_neural.json?v=3';
  var WINDOW = 2;         // seconds of activity in view
  // equal margins on opposite sides center the heat map; the axis labels sit inside them
  var PAD_X = 32, PAD_Y = 20;   // CSS pixels
  var NOW = 0.5;          // where the current moment sits across the heat map
  var LABEL = 11;         // distance from an axis line to the middle of its label, in CSS pixels
  var TRIAL_GAP = 20;     // empty space between trials, in CSS pixels

  var SPIKE_URL = 'static/data/teaser_spikes.json?v=10';
  var VIDEO_URL = 'static/data/teaser_video.json?v=10';
  // Sweep from below, from one profile through the front to the other, easing at each end.
  var YAW = -Math.PI / 2, PITCH = -0.39;
  var ORBIT_PERIOD = 12;
  var PIVOT = [0.02, -0.2, -0.25];   // middle of the mouse, rig and wheel, so the orbit stays centered
  var cloudOpts = { interactive: false, spin: false, yaw: YAW, pitch: PITCH, pivot: PIVOT, zoom: 2.5, discrete: true };
  var views = [
    new Cloud.View(document.getElementById('loop-cloud-dec'),
      Object.assign({}, cloudOpts, { pivot: [0.02, -0.27, -0.2], zoom: 2.35 })),
    new Cloud.View(document.getElementById('loop-cloud-enc'), cloudOpts)
  ];
  var panels = [
    { cv: document.getElementById('loop-spikes'), row: 'decode', W: 0, H: 0 },
    { cv: document.getElementById('loop-rates'), row: 'encode', W: 0, H: 0 }
  ];
  panels.forEach(function (p) { p.ctx = p.cv.getContext('2d'); });
  var data = null, nF = 0, neural = null;
  var playing = !reduce, cloudClock = 0, orbitClock = 0;

  /* ---------- recorded and predicted firing rates of the displayed trials ---------- */
  function b64(str) {
    var bin = atob(str), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function unpack(json) {
    ['decode', 'encode'].forEach(function (row) {
      json[row].rates = b64(json[row].rates);
    });
    return json;
  }

  /* ---------- drawing ---------- */
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  function size(p) {
    var w = p.cv.clientWidth, h = p.cv.clientHeight;
    if (!w || !h || (w === p.W && h === p.H)) return;
    p.W = w; p.H = h; p.strip = null; p.cv.width = Math.round(w * dpr); p.cv.height = Math.round(h * dpr);
  }
  // magma: near black (low) through purple and coral to cream (high)
  var MAGMA = [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
    [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]];
  var LUT = [];
  for (var k = 0; k < 256; k++) {
    var pos = k / 255 * (MAGMA.length - 1), i0 = Math.min(MAGMA.length - 2, Math.floor(pos));
    LUT.push(MAGMA[i0].map(function (v, j) {
      return Math.round(v + (pos - i0) * (MAGMA[i0 + 1][j] - v));
    }));
  }
  // firing rates as a heat map, blended over time but never between neurons
  function drawRates(ctx, clip, W, H) {
    var n = clip.n_neurons, bins = clip.n_bins, len = clip.trial_bins;
    var gap = Math.round(TRIAL_GAP * dpr / 2);
    ctx.imageSmoothingEnabled = true;
    for (var t = 0; t < bins / len; t++) {
      // one image per trial, so scaling never mixes neighboring trials
      var src = document.createElement('canvas'), sctx = src.getContext('2d');
      src.width = len; src.height = n;
      var img = sctx.createImageData(len, n);
      for (var b = 0; b < len; b++) {
        for (var c = 0; c < n; c++) {
          var rgb = LUT[clip.rates[(t * len + b) * n + c]], o = 4 * (c * len + b);
          img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
        }
      }
      sctx.putImageData(img, 0, 0);
      // each trial keeps its one-second slot and gives up half a gap at either end
      var x0 = Math.round(t * len * W / bins) + gap, x1 = Math.round((t + 1) * len * W / bins) - gap;
      for (var r = 0; r < n; r++) {
        // whole pixels, so there are no seams between rows
        var y = Math.round(r * H / n);
        ctx.drawImage(src, 0, r, len, 1, x0, y, x1 - x0, Math.round((r + 1) * H / n) - y);
      }
    }
  }
  // the whole loop is drawn once, in device pixels, then scrolled
  function drawStrip(p, plotW, plotH) {
    var clip = neural[p.row], strip = document.createElement('canvas');
    strip.width = Math.round(plotW * clip.n_bins / (WINDOW * neural.fps)); strip.height = plotH;
    drawRates(strip.getContext('2d'), clip, strip.width, plotH);
    return strip;
  }
  function drawAxes(ctx, left, top, right, bottom) {
    var line = Math.max(1, Math.round(1.25 * dpr));
    ctx.fillStyle = '#fff';
    ctx.fillRect(left - line, top, line, bottom - top + line);
    ctx.fillRect(left - line, bottom, right - left + line, line);
    ctx.font = '500 ' + 11 * dpr + 'px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('Time', (left + right) / 2, bottom + LABEL * dpr);
    ctx.save();
    ctx.translate(left - LABEL * dpr, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('Neuron', 0, 0);
    ctx.restore();
  }
  // rates are scaled per neuron, so the bar runs from low to high rather than in Hz
  function drawColorBar(ctx, right, top, bottom) {
    var x = right + Math.round(7 * dpr), w = Math.round(6 * dpr), h = bottom - top;
    for (var y = 0; y < h; y++) {
      ctx.fillStyle = 'rgb(' + LUT[Math.round(255 * (1 - y / (h - 1)))].join(',') + ')';
      ctx.fillRect(x, top + y, w, 1);
    }
    // a thin outline keeps the dark end visible on the black panel
    ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = Math.max(1, Math.round(0.75 * dpr));
    ctx.strokeRect(x - ctx.lineWidth / 2, top - ctx.lineWidth / 2, w + ctx.lineWidth, h + ctx.lineWidth);
    ctx.fillStyle = '#fff';
    ctx.font = '500 ' + 10 * dpr + 'px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('High', x + w / 2, top - 9 * dpr);
    ctx.fillText('Low', x + w / 2, bottom + LABEL * dpr);
    ctx.save();
    ctx.translate(x + w + 9 * dpr, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('Firing rate', 0, 0);
    ctx.restore();
  }
  // the current moment of the video; cyan stands out from every heat map color
  function drawNow(ctx, x, top, bottom) {
    var w = Math.max(2, Math.round(2 * dpr)), tip = 5 * dpr;
    // one soft pulse per second, steady while paused or with reduced motion
    ctx.globalAlpha = playing && !reduce ? 0.65 + 0.35 * Math.cos(2 * Math.PI * orbitClock) : 1;
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(x - w, top, 2 * w, bottom - top);
    ctx.fillStyle = '#5fe6ff';
    ctx.fillRect(x - w / 2, top - dpr, w, bottom - top + dpr);
    ctx.beginPath();
    ctx.moveTo(x - tip, top - dpr - tip * 1.2); ctx.lineTo(x + tip, top - dpr - tip * 1.2); ctx.lineTo(x, top);
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  function drawNeural(p) {
    if (!p.W) return;
    var ctx = p.ctx, left = Math.round(PAD_X * dpr), top = Math.round(PAD_Y * dpr);
    var right = p.cv.width - left, bottom = p.cv.height - top;
    if (!p.strip) p.strip = drawStrip(p, right - left, bottom - top);
    var now = Math.round(left + NOW * (right - left));
    var W = p.strip.width, x = now - Math.round(W * cloudClock / (nF * SEG));
    ctx.clearRect(0, 0, p.cv.width, p.cv.height);
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip();
    // the loop repeats, so its end comes before its start and its start follows its end
    for (var k = -1; k <= 1; k++) ctx.drawImage(p.strip, x + k * W, top);
    ctx.restore();
    drawAxes(ctx, left, top, right, bottom);
    drawColorBar(ctx, right, top, bottom);
    drawNow(ctx, now, top, bottom);
  }
  var inputs = document.getElementById('loop-inputs');
  var decoded = document.getElementById('loop-decoded');
  var inputFrame = -1;
  function drawAll() {
    var frameIndex = Math.floor(cloudClock / SEG + 1e-9) % nF;
    if (inputFrame !== frameIndex) {
      inputFrame = frameIndex;
      decoded.style.transform = inputs.style.transform = 'translateY(' + (-100 * frameIndex / nF) + '%)';
    }
    panels.forEach(function (p) { size(p); drawNeural(p); });
    var yaw = YAW * Math.cos(2 * Math.PI * orbitClock / ORBIT_PERIOD);
    views.forEach(function (v) {
      v.yaw = yaw;
      v.pitch = PITCH + 0.16 * Math.sin(yaw) ** 2;
      v.setFrame(frameIndex, false);
      // Paint with the camera strips in this animation frame.
      v.render();
      v.dirty = false;
    });
  }

  /* ---------- playback ---------- */
  function setPlaying(on) {
    playing = on; fig.classList.toggle('is-paused', !on);
    playBtn.setAttribute('aria-pressed', on); playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    if (on) kick(); else if (data) drawAll();
  }
  playBtn.addEventListener('click', function () { setPlaying(!playing); });

  var visible = true, raf = 0, last = null;
  function frame(now) {
    raf = 0;
    if (!playing || !visible || document.hidden) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    cloudClock = (cloudClock + dt) % (nF * SEG);
    orbitClock = (orbitClock + dt) % ORBIT_PERIOD;
    drawAll();
    kick();
  }
  function kick() { if (!raf && data) raf = requestAnimationFrame(frame); }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) kick(); }, { threshold: 0.05 }).observe(fig);
  }
  document.addEventListener('visibilitychange', function () { if (!document.hidden) kick(); });
  if ('ResizeObserver' in window) {
    new ResizeObserver(function () { if (data) drawAll(); }).observe(fig);
  }

  var neuralP = fetch(NEURAL_URL).then(function (r) {
    if (!r.ok) throw new Error('neural clip ' + r.status);
    return r.json();
  });
  function loadClip(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error('cloud clip ' + r.status);
      return r.json();
    }).then(Cloud.loadSession);
  }
  Promise.all([loadClip(SPIKE_URL), loadClip(VIDEO_URL), neuralP, decoded.decode(), inputs.decode()]).then(function (res) {
    nF = res[0].frames.length;
    if (nF !== res[1].frames.length || nF < 2 ||
        [decoded, inputs].some(function (im) { return im.naturalHeight * 2 !== im.naturalWidth * nF; })) {
      throw new Error('Mismatched cloud and camera frames');
    }
    views.forEach(function (v, i) { v.setSession(res[i], 0); });
    neural = unpack(res[2]);
    if (['decode', 'encode'].some(function (row) {
      return Math.abs(neural[row].n_bins / neural.fps - nF * SEG) > 1e-6;
    })) throw new Error('Mismatched activity');
    data = res[0];
    status.hidden = true;
    drawAll();
    setPlaying(playing);
  }).catch(function (err) {
    console.error(err);
    status.textContent = 'Could not load the reconstruction (serve the page over http).';
  });
})();
