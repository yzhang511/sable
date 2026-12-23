/* The decoding row shows Mouse B and the encoding row Mouse A. Within each row, the cloud,
 * the camera strip and the neural activity show the same held-out trial, and the playhead
 * marks the time bin of the current frame. The activity is exported by
 * tools/build_teaser_neural.py: 48 neurons per row, in 60 Hz bins.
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
  var NEURAL_URL = 'static/data/teaser_neural.json?v=1';
  var AHEAD = 0.55;       // opacity of activity the playhead has not reached
  var SPLIT = 10;         // px between the observed and predicted halves
  var COL = { bg: '#07080b', ink: '#ececf1' };

  var SPIKE_URL = 'static/data/teaser_spikes.json?v=5';
  var CLIP_URL = 'static/data/teaser_clip.json?v=23';
  // Sweep from below, from one profile through the front to the other, easing at each end.
  var YAW = -Math.PI / 2, PITCH = -0.39;
  var ORBIT_PERIOD = 12;
  var PIVOT = [0.05, -0.21, -0.36];   // middle of the mouse, rig and wheel, so the orbit stays centered
  var cloudOpts = { interactive: false, spin: false, yaw: YAW, pitch: PITCH, pivot: PIVOT, zoom: 1.7, discrete: true };
  var views = [
    new Cloud.View(document.getElementById('loop-cloud-dec'),
      Object.assign({}, cloudOpts, { pivot: [0.02, -0.27, -0.2], zoom: 2.2 })),
    new Cloud.View(document.getElementById('loop-cloud-enc'), cloudOpts)
  ];
  var panels = [
    { cv: document.getElementById('loop-spikes'), row: 'decode', W: 0, H: 0 },
    { cv: document.getElementById('loop-rates'), row: 'encode', W: 0, H: 0 }
  ];
  panels.forEach(function (p) { p.ctx = p.cv.getContext('2d'); });
  var data = null, nF = 0, neural = null;
  var playing = !reduce, cloudClock = 0, orbitClock = 0;

  /* ---------- recorded and predicted activity of the two displayed trials ---------- */
  function b64(str) {
    var bin = atob(str), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function unpack(json) {
    ['decode', 'encode'].forEach(function (row) {
      var clip = json[row];
      clip.counts = b64(clip.counts); clip.pred = b64(clip.pred);
    });
    return json;
  }

  /* ---------- drawing ---------- */
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  function size(p) {
    var w = p.cv.clientWidth, h = p.cv.clientHeight;
    if (!w || !h || (w === p.W && h === p.H)) return;
    p.W = w; p.H = h; p.cv.width = Math.round(w * dpr); p.cv.height = Math.round(h * dpr);
  }
  // one band of rows: spike counts as cells, or predicted rates as a continuous heat strip
  function drawBand(ctx, clip, values, isRate, top, W, H, now) {
    var n = clip.n_neurons, bins = clip.n_bins, colW = W / bins, rowH = H / n;
    var gapX = isRate ? 0 : Math.min(1, colW * 0.2), gapY = isRate ? 0 : Math.min(1, rowH * 0.25);
    var snap = function (x) { return Math.round(x * dpr) / dpr; };   // no seams between cells
    ctx.fillStyle = COL.ink;
    for (var b = 0; b < bins; b++) {
      var seen = b <= now ? 1 : AHEAD;
      for (var c = 0; c < n; c++) {
        var v = values[b * n + c];
        if (!v) continue;
        ctx.globalAlpha = seen * (isRate ? 0.95 * v / 255 : v > 1 ? 1 : 0.62);
        var x = snap(b * colW), y = snap(top + c * rowH);
        ctx.fillRect(x, y, snap((b + 1) * colW) - x - gapX, Math.max(1 / dpr, snap(top + (c + 1) * rowH) - y - gapY));
      }
    }
    ctx.globalAlpha = 1;
  }
  function drawNeural(p, frameIndex) {
    var W = p.W, H = p.H;
    if (!W) return;
    var ctx = p.ctx, clip = neural[p.row], now = clip.frames[frameIndex], colW = W / clip.n_bins;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);
    if (p.row === 'decode') drawBand(ctx, clip, clip.counts, false, 0, W, H, now);
    else {
      var half = (H - SPLIT) / 2;
      drawBand(ctx, clip, clip.counts, false, 0, W, half, now);
      drawBand(ctx, clip, clip.pred, true, half + SPLIT, W, half, now);
      // a bar between the halves marks the stretch of the trial that the video covers
      var x0 = clip.frames[0] * colW, x1 = (clip.frames[clip.frames.length - 1] + 1) * colW;
      ctx.fillStyle = COL.ink; ctx.globalAlpha = 0.7;
      ctx.fillRect(x0, half + SPLIT / 2 - 1, x1 - x0, 2); ctx.globalAlpha = 1;
    }
    // playhead on the bin of the current frame
    ctx.fillStyle = COL.ink; ctx.fillRect((now + 1) * colW - 0.75, 0, 1.5, H);
  }
  var inputs = document.getElementById('loop-inputs');
  var decoded = document.getElementById('loop-decoded');
  var inputFrame = -1;
  function drawAll() {
    // the clip plays forward then backward, so the loop has no jump
    var cycle = 2 * (nF - 1);
    var step = Math.floor(cloudClock / SEG + 1e-9) % cycle;
    var frameIndex = Math.min(step, cycle - step);
    if (inputFrame !== frameIndex) {
      inputFrame = frameIndex;
      decoded.style.transform = inputs.style.transform = 'translateY(' + (-100 * frameIndex / nF) + '%)';
    }
    panels.forEach(function (p) { size(p); drawNeural(p, frameIndex); });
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
    if (on) kick();
  }
  playBtn.addEventListener('click', function () { setPlaying(!playing); });

  var visible = true, raf = 0, last = null;
  function frame(now) {
    raf = 0;
    if (!playing || !visible || document.hidden) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    cloudClock = (cloudClock + dt) % (2 * (nF - 1) * SEG);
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
  Promise.all([loadClip(SPIKE_URL), loadClip(CLIP_URL), neuralP, decoded.decode(), inputs.decode()]).then(function (res) {
    nF = res[0].frames.length;
    if (nF !== res[1].frames.length || nF < 2 ||
        [decoded, inputs].some(function (im) { return im.naturalHeight * 2 !== im.naturalWidth * nF; })) {
      throw new Error('Mismatched cloud and camera frames');
    }
    views.forEach(function (v, i) { v.setSession(res[i], 0); });
    neural = unpack(res[2]);
    if (neural.decode.frames.length !== nF || neural.encode.frames.length !== nF) throw new Error('Mismatched activity');
    data = res[0];
    status.hidden = true;
    drawAll();
    setPlaying(playing);
  }).catch(function (err) {
    console.error(err);
    status.textContent = 'Could not load the reconstruction (serve the page over http).';
  });
})();
