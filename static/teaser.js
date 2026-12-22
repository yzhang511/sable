/* Teaser: a live two-way loop between neural activity and SABLE's 3D behavior.
 *
 * One clock drives both panels. The 3D panel plays the real SABLE reconstructions of held-out
 * mouse A (static/data, via SableCloud), blending continuously between its saved moments. The
 * neural panel is ILLUSTRATIVE: 64 simulated neurons whose firing rates follow the motion of
 * body regions of that same cloud, so spikes and movement stay coupled.
 *
 * - Decode: recorded spikes scroll in (NeuroLens-style raster, playhead at the right edge) and
 *   the cloud is labeled as the decoded output.
 * - Encode: the cloud is the input and the raster shows the predicted firing rates as a heat map.
 * The two directions alternate every PHASE seconds; the buttons switch directly.
 */
(function () {
  'use strict';
  var fig = document.getElementById('loop');
  var Cloud = window.SableCloud;
  if (!fig || !Cloud) return;
  var raster = document.getElementById('loop-raster');
  var rctx = raster.getContext('2d');
  var status = document.getElementById('loop-status');
  var playBtn = document.getElementById('loop-play');
  var modeBtns = Array.prototype.slice.call(fig.querySelectorAll('.loop-mode'));
  var roles = Array.prototype.slice.call(fig.querySelectorAll('.loop-role'));
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var SEG = 1.5;          // s between saved cloud moments
  var WINDOW = 4;         // s of activity visible in the raster
  var PHASE = 9;          // s per direction before switching
  var FLASH = 0.25;       // s a spike stays lit after the playhead
  var FADE_FRAC = 0.3;    // leftmost fraction of the raster that fades out
  var N_NEURONS = 64, N_REGIONS = 4, DT = 0.002;
  var COL = { bg: '#07080b', ink: '#d6d9e2', head: '#ececf1', heat: [240, 163, 94] };
  var REGION_COL = ['#b9a6ff', '#f6a862', '#4E86E0', '#7fc8a9'];

  var view = new Cloud.View(document.getElementById('loop-cloud'), { spin: true, yaw: 0.45, pitch: 0.14, zoom: 1.3 });
  var data = null, nF = 0, D = 0, neurons = [], energy = null;
  var mode = 'decode', playing = !reduce, clock = WINDOW, phaseT = 0;

  /* ---------- seeded randomness so the simulation is identical on every load ---------- */
  var seed = 7;
  function rand() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

  /* ---------- simulated neurons, driven by region motion of the real cloud ---------- */
  function buildNeurons() {
    var n = data.n, f0 = data.frames[0], s = data.meta.scale, vis = [];
    for (var i = 0; i < n; i++) if (f0.lum[i] >= 16) vis.push(i);
    // farthest-point anchors split the visible mouse into regions
    var anchors = [vis[Math.floor(vis.length / 2)]];
    while (anchors.length < N_REGIONS) {
      var best = -1, bestD = -1;
      for (var v = 0; v < vis.length; v += 7) {
        var p = vis[v], dmin = 1e9;
        for (var a = 0; a < anchors.length; a++) {
          var q = anchors[a], dx = f0.xyz[3 * p] - f0.xyz[3 * q], dy = f0.xyz[3 * p + 1] - f0.xyz[3 * q + 1], dz = f0.xyz[3 * p + 2] - f0.xyz[3 * q + 2];
          dmin = Math.min(dmin, dx * dx + dy * dy + dz * dz);
        }
        if (dmin > bestD) { bestD = dmin; best = p; }
      }
      anchors.push(best);
    }
    var region = new Int8Array(vis.length);
    vis.forEach(function (p, k) {
      var bi = 0, bd = 1e18;
      anchors.forEach(function (q, a) {
        var dx = f0.xyz[3 * p] - f0.xyz[3 * q], dy = f0.xyz[3 * p + 1] - f0.xyz[3 * q + 1], dz = f0.xyz[3 * p + 2] - f0.xyz[3 * q + 2], d = dx * dx + dy * dy + dz * dz;
        if (d < bd) { bd = d; bi = a; }
      });
      region[k] = bi;
    });
    // energy[r][k]: how far region r moves (relative to the whole cloud) from moment k to k+1
    energy = [];
    for (var r = 0; r < N_REGIONS; r++) energy.push(new Float32Array(nF));
    for (var k = 0; k < nF; k++) {
      var A = data.frames[k].xyz, B = data.frames[(k + 1) % nF].xyz, g = [0, 0, 0];
      vis.forEach(function (p) { for (var c = 0; c < 3; c++) g[c] += B[3 * p + c] - A[3 * p + c]; });
      g = g.map(function (x) { return x / vis.length; });
      var sum = new Float64Array(N_REGIONS), cnt = new Float64Array(N_REGIONS);
      vis.forEach(function (p, j) {
        var dx = B[3 * p] - A[3 * p] - g[0], dy = B[3 * p + 1] - A[3 * p + 1] - g[1], dz = B[3 * p + 2] - A[3 * p + 2] - g[2];
        sum[region[j]] += Math.sqrt(dx * dx + dy * dy + dz * dz) * s; cnt[region[j]]++;
      });
      for (r = 0; r < N_REGIONS; r++) energy[r][k] = cnt[r] ? sum[r] / cnt[r] : 0;
    }
    // keep what is specific to each region: subtract the across-region mean, at half weight
    for (k = 0; k < nF; k++) {
      var mean = 0;
      for (r = 0; r < N_REGIONS; r++) mean += energy[r][k] / N_REGIONS;
      for (r = 0; r < N_REGIONS; r++) energy[r][k] -= 0.5 * mean;
    }
    energy.forEach(function (e) {   // each region's motion scaled to [0.05, 1] so every region bursts
      var lo = Math.min.apply(null, e), hi = Math.max.apply(null, e);
      for (var k2 = 0; k2 < e.length; k2++) e[k2] = 0.05 + 0.95 * (hi > lo ? (e[k2] - lo) / (hi - lo) : 0.5);
    });
    // neurons: most tuned to one region (with a lag), some untuned; rows grouped by region
    neurons = [];
    for (var m = 0; m < N_NEURONS; m++) {
      var tuned = rand() > 0.1;
      neurons.push({
        region: tuned ? Math.floor(rand() * N_REGIONS) : N_REGIONS,
        base: tuned ? 0.3 + rand() * 1.5 : 2 + rand() * 6,
        gain: tuned ? 45 + rand() * 60 : 0,
        lag: rand() * 0.15,
        sharp: 1 + rand() * 1.5
      });
    }
    neurons.sort(function (a, b) { return a.region - b.region || b.gain - a.gain; });
    neurons.forEach(function (nr) {
      nr.spikes = []; nr.peak = 0;
      for (var t = 0; t < D; t += DT) {
        var r = rate(nr, t);
        if (r > nr.peak) nr.peak = r;
        if (rand() < r * DT) nr.spikes.push(t);
      }
      // heat scale: tuned neurons span base..peak, untuned ones stay a faint constant
      nr.scale = Math.max(1, nr.peak - nr.base);
    });
  }
  // speed profile inside a segment: derivative of smootherstep, peak-normalized
  function speed(u) { return 16 * u * u * (1 - u) * (1 - u); }
  function wrap(t) { return ((t % D) + D) % D; }
  function rate(nr, t) {
    if (nr.region >= N_REGIONS) return nr.base;
    var tt = wrap(t - nr.lag), k = Math.floor(tt / SEG), u = tt / SEG - k;
    return nr.base + nr.gain * Math.pow(energy[nr.region][k % nF] * speed(u), nr.sharp);
  }
  function smoother(u) { return u * u * u * (u * (u * 6 - 15) + 10); }

  /* ---------- drawing ---------- */
  var dpr = Math.min(2, window.devicePixelRatio || 1), W = 0, H = 0;
  function size() {
    var w = raster.clientWidth, h = raster.clientHeight;
    if (!w || !h || (w === W && h === H)) return;
    W = w; H = h; raster.width = Math.round(W * dpr); raster.height = Math.round(H * dpr);
  }
  function fadeAt(x) { var u = x / (W * FADE_FRAC); return u >= 1 ? 1 : u * u; }
  function drawRaster(t) {
    if (!W) return;
    var ctx = rctx, t0 = t - WINDOW, pxs = W / WINDOW, strip = 4, x0 = strip + 3;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL.bg; ctx.fillRect(0, 0, W, H);
    var rowH = H / N_NEURONS, tick = Math.max(1, rowH - 0.6);
    var xOf = function (s) { return (s - t0) * pxs; };
    if (mode === 'decode') {
      var lit = [];
      ctx.fillStyle = COL.ink;
      neurons.forEach(function (nr, c) {
        var y = c * rowH + (rowH - tick) / 2;
        for (var off = -D; off <= D; off += D) {
          var sp = nr.spikes;
          for (var i = 0; i < sp.length; i++) {
            var x = xOf(sp[i] + off);
            if (x < x0 || x > W) continue;
            var age = (W - x) / pxs;
            if (age <= FLASH) lit.push([x, y, (1 - age / FLASH) * (1 - age / FLASH)]);
            else { ctx.globalAlpha = fadeAt(x); ctx.fillRect(x, y, 1.25, tick); }
          }
        }
      });
      ctx.fillStyle = COL.head;
      lit.forEach(function (l) {
        ctx.globalAlpha = 0.45 * l[2]; ctx.fillRect(l[0] - 1.5 - 2 * l[2], l[1] - 1, 3 + 4 * l[2], tick + 2);
        ctx.globalAlpha = 1; ctx.fillRect(l[0] - 0.5 * l[2], l[1], 1.25 + 1.5 * l[2], tick);
      });
    } else {
      // predicted firing rate per neuron as a heat strip, brightest at the playhead
      var step = 3, h = COL.heat;
      ctx.fillStyle = 'rgb(' + h[0] + ',' + h[1] + ',' + h[2] + ')';
      neurons.forEach(function (nr, c) {
        var y = c * rowH;
        for (var x = x0; x < W; x += step) {
          var a = nr.region < N_REGIONS ? Math.pow(Math.min(1, (rate(nr, t0 + x / pxs) - nr.base) / nr.scale), 0.6) : 0.1;
          if (a < 0.04) continue;
          ctx.globalAlpha = a * fadeAt(x);
          ctx.fillRect(x, y, step + 0.5, Math.max(1, rowH - 0.4));
        }
      });
    }
    ctx.globalAlpha = 1;
    // region strip on the left: which body region each simulated neuron follows
    neurons.forEach(function (nr, c) {
      ctx.fillStyle = nr.region < N_REGIONS ? REGION_COL[nr.region] : '#3a3d48';
      ctx.globalAlpha = 0.8; ctx.fillRect(0, c * rowH, strip, Math.max(1, rowH - 0.4));
    });
    ctx.globalAlpha = 1;
    // playhead at the right edge
    var g = ctx.createLinearGradient(W - 28, 0, W, 0);
    g.addColorStop(0, 'rgba(236,236,241,0)'); g.addColorStop(1, 'rgba(236,236,241,0.10)');
    ctx.fillStyle = g; ctx.fillRect(W - 28, 0, 28, H);
    ctx.fillStyle = COL.head; ctx.globalAlpha = 0.9; ctx.fillRect(W - 1.5, 0, 1.5, H); ctx.globalAlpha = 1;
  }
  function drawCloud(t) {
    var tt = wrap(t), k = Math.floor(tt / SEG) % nF, u = tt / SEG - Math.floor(tt / SEG);
    view.setBlend(k, (k + 1) % nF, smoother(u));
  }

  /* ---------- modes and playback ---------- */
  function setMode(m) {
    mode = m; phaseT = 0; fig.dataset.mode = m;
    modeBtns.forEach(function (b) { var on = b.dataset.mode === m; b.classList.toggle('is-active', on); b.setAttribute('aria-pressed', on); });
    roles.forEach(function (r) { r.textContent = r.getAttribute('data-' + m); });
    if (data) drawRaster(clock);
  }
  function setPlaying(on) {
    playing = on; fig.classList.toggle('is-paused', !on);
    playBtn.setAttribute('aria-pressed', on); playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    if (on) kick();
  }
  modeBtns.forEach(function (b) { b.addEventListener('click', function () { setMode(b.dataset.mode); }); });
  playBtn.addEventListener('click', function () { setPlaying(!playing); });

  var visible = true, raf = 0, last = null;
  function frame(now) {
    raf = 0;
    if (!playing || !visible || document.hidden) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    clock += dt; if (clock > D + WINDOW) clock -= D;
    phaseT += dt;
    if (phaseT >= PHASE) setMode(mode === 'decode' ? 'encode' : 'decode');
    fig.style.setProperty('--phase', Math.min(1, phaseT / PHASE).toFixed(4));
    size(); drawRaster(clock); drawCloud(clock);
    kick();
  }
  function kick() { if (!raf && data) raf = requestAnimationFrame(frame); }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) kick(); }, { threshold: 0.05 }).observe(fig);
  }
  document.addEventListener('visibilitychange', function () { if (!document.hidden) kick(); });
  if ('ResizeObserver' in window) new ResizeObserver(function () { size(); if (data) drawRaster(clock); }).observe(raster);

  Cloud.load().then(function (m) { return Cloud.loadSession(m.sessions[0]); }).then(function (d) {
    data = d; nF = d.frames.length; D = nF * SEG;
    view.setSession(d, 0);
    buildNeurons();
    status.hidden = true;
    size(); drawRaster(clock); drawCloud(clock);
    setPlaying(playing);
  }).catch(function (err) {
    console.error(err);
    status.textContent = 'Could not load the reconstruction (serve the page over http).';
  });
})();
