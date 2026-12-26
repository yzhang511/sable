/* The decoding row shows Mouse B and the encoding row Mouse A. Each row joins four held-out
 * one-second trials and plays them forward in real time. One clock drives the cloud, the camera
 * strip and the scrolling activity, where a glowing front at the right edge is the current moment. The activity is
 * exported by tools/build_teaser_neural.py: 48 neurons per row, in 60 Hz bins.
 */
(function () {
  'use strict';
  var film = document.getElementById('teaser-film');
  if (film && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    film.muted = true;
    film.play().catch(function () { /* The native controls allow manual playback. */ });
  }
})();

document.querySelectorAll('.loop').forEach(function (fig) {
  'use strict';
  function part(name) { return fig.querySelector('#' + fig.id + '-' + name); }
  var Cloud = window.SableCloud;
  if (!Cloud) return;
  var status = part('status');
  var playBtns = fig.querySelectorAll('.loop-play');   // one per row, sharing one state
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var SEG = 0.10;         // seconds per shared camera and cloud frame
  var NEURAL_URL = 'static/data/teaser_neural.json?v=3';
  var WINDOW = 2;         // seconds of activity in view
  // equal margins on opposite sides center the heat map; the axis labels sit inside them
  var PAD_X = 32, PAD_Y = 20;   // CSS pixels
  var FLASH = 0.3;        // seconds that new activity stays lit behind the front
  var LABEL = 11;         // distance from an axis line to the middle of its label, in CSS pixels
  var TRIAL_GAP = 20;     // empty space between trials, in CSS pixels

  var SPIKE_URL = 'static/data/teaser_spikes.json?v=16';
  var VIDEO_URL = 'static/data/teaser_video.json?v=16';
  // Sweep from below, from one profile through the front to the other, easing at each end.
  var YAW = -Math.PI / 2, PITCH = -0.39;
  var ORBIT_PERIOD = 12;
  var PIVOT = [0.02, -0.2, -0.25];   // middle of the mouse, rig and wheel, so the orbit stays centered
  var cloudOpts = { interactive: false, spin: false, yaw: YAW, pitch: PITCH, pivot: PIVOT, zoom: 2.5, discrete: true };
  var views = [
    new Cloud.View(part('cloud-dec'),
      Object.assign({}, cloudOpts, { pivot: [0.02, -0.27, -0.2], zoom: 2.35 })),
    new Cloud.View(part('cloud-enc'), cloudOpts)
  ];
  var panels = [
    { cv: part('spikes'), row: 'decode', W: 0, H: 0 },
    { cv: part('rates'), row: 'encode', W: 0, H: 0 }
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
  // with glow, white that is more opaque the higher the rate, for the flash at the front
  function drawRates(ctx, clip, W, H, glow) {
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
          var v = clip.rates[(t * len + b) * n + c], o = 4 * (c * len + b);
          var rgb = glow ? [255, 255, 255] : LUT[v];
          img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = glow ? v * v / 255 : 255;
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
  function drawStrip(p, plotW, plotH, glow) {
    var clip = neural[p.row], strip = document.createElement('canvas');
    strip.width = Math.round(plotW * clip.n_bins / (WINDOW * neural.fps)); strip.height = plotH;
    drawRates(strip.getContext('2d'), clip, strip.width, plotH, glow);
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
    var x = right + Math.round(9 * dpr), w = Math.round(6 * dpr), h = bottom - top;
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
  // the front of the activity, as on the NeuroLens page: new activity arrives lit and then fades
  var lit = document.createElement('canvas'), lctx = lit.getContext('2d');
  function drawFront(p, pos, right, top, bottom) {
    var ctx = p.ctx, clip = neural[p.row], n = clip.n_neurons, len = clip.trial_bins, h = bottom - top;
    var fw = Math.round(FLASH * p.strip.width / (nF * SEG)), g;
    // whiten the newest stretch where neurons fire, fading with age
    lit.width = fw; lit.height = h;
    lctx.drawImage(p.glow, fw - pos, 0);
    lctx.drawImage(p.glow, fw - pos - p.glow.width, 0);
    lctx.globalCompositeOperation = 'destination-in';
    g = lctx.createLinearGradient(0, 0, fw, 0);
    g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(0.5, 'rgba(0,0,0,0.25)'); g.addColorStop(1, '#000');
    lctx.fillStyle = g; lctx.fillRect(0, 0, fw, h);
    ctx.save();
    ctx.drawImage(lit, right - fw, top);
    // a soft halo leading into the front, with one gentle pulse per second
    var pulse = playing && !reduce ? 0.5 + 0.5 * Math.cos(2 * Math.PI * orbitClock) : 1;
    g = ctx.createLinearGradient(right - 26 * dpr, 0, right, 0);
    g.addColorStop(0, 'rgba(236,236,241,0)'); g.addColorStop(1, 'rgba(236,236,241,' + (0.12 + 0.28 * pulse) + ')');
    ctx.fillStyle = g; ctx.fillRect(right - 26 * dpr, top, 26 * dpr, h);
    // each neuron flashes at the front as strongly as it fires; the gaps between trials stay dark
    var slot = p.strip.width * len / clip.n_bins, gap = Math.round(TRIAL_GAP * dpr / 2);
    var trial = Math.min(clip.n_bins / len - 1, Math.floor(pos / slot));
    var u = (pos - trial * slot - gap) / (slot - 2 * gap);
    if (u >= 0 && u < 1) {
      var bin = trial * len + Math.floor(u * len);
      g = ctx.createLinearGradient(right - 12 * dpr, 0, right + 5 * dpr, 0);
      g.addColorStop(0, 'rgba(255,255,255,0)'); g.addColorStop(12 / 17, '#fff'); g.addColorStop(1, 'rgba(255,255,255,0)');
      ctx.fillStyle = g;
      for (var c = 0; c < n; c++) {
        var v = clip.rates[bin * n + c] / 255, y = Math.round(c * h / n);
        ctx.globalAlpha = v * v;
        ctx.fillRect(right - 12 * dpr, top + y, 17 * dpr, Math.round((c + 1) * h / n) - y);
      }
    }
    ctx.restore();
    ctx.fillStyle = '#ececf1';
    ctx.fillRect(right - Math.round(dpr), top, Math.max(2, Math.round(1.5 * dpr)), h);
  }
  function drawNeural(p) {
    if (!p.W) return;
    var ctx = p.ctx, left = Math.round(PAD_X * dpr), top = Math.round(PAD_Y * dpr);
    var right = p.cv.width - left, bottom = p.cv.height - top;
    if (!p.strip) {
      p.strip = drawStrip(p, right - left, bottom - top, false);
      p.glow = drawStrip(p, right - left, bottom - top, true);
    }
    var W = p.strip.width, pos = Math.round(W * cloudClock / (nF * SEG)), x = right - pos;
    ctx.clearRect(0, 0, p.cv.width, p.cv.height);
    ctx.save();
    ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip();
    // the loop repeats, so the stretch before its start is its own end
    ctx.drawImage(p.strip, x - W, top);
    ctx.drawImage(p.strip, x, top);
    ctx.restore();
    drawAxes(ctx, left, top, right, bottom);
    drawColorBar(ctx, right, top, bottom);
    drawFront(p, pos, right, top, bottom);
  }
  // left and right views of both rows; each image is a sheet with one row per frame
  var sheets = Array.prototype.slice.call(fig.querySelectorAll('.loop-view img'));
  var inputFrame = -1;
  // The detail view shares the spike clip and clock with the pipeline above.
  const element = name => document.getElementById('dec-' + name);
  const seek = element('seek'), trial = element('trial'), rate = element('rate');
  const model = new Cloud.View(element('model'), {cover: true, discrete: true, spin: false, interactive: false});
  const video = element('video').getContext('2d');
  const render = element('render').getContext('2d');
  // Each row of the decoded sheet contains the left and right views, in that order.
  const decodedViews = part('decoded').querySelector('img');
  const recorded = new Image();
  recorded.src = 'static/images/ibl/dec-recorded.webp';
  const rightPaws = new Image();
  rightPaws.src = 'static/images/ibl/dec-paws-right.webp';
  let mouthClip;
  const partButtons = fig.querySelectorAll('#dec-parts button');
  let motion, region = 'Paws', previous = -1;
  function selectRegion(name) {
    region = name;
    const tongue = name === 'Tongue';
    const clip = tongue ? mouthClip : data;
    if (clip && model.data !== clip) model.setSession(clip, 0);
    model.pivot = tongue ? [-.17, -.12, -.10] : [0, -.32, -.21];
    model.zoom = tongue ? clip.meta.zoom * 1.55 : 10;
    model.pointScale = tongue ? 1 : model.zoom / 3.5;
    model.yaw = tongue ? -.19 : Math.PI / 2;
    model.pitch = tongue ? -.12 : -.15;
    model.dirty = true;
    partButtons.forEach(b => b.setAttribute('aria-pressed', b.textContent === name));
    previous = -1;
    if (data) drawAll();
  }
  partButtons.forEach(b => b.onclick = () => selectRegion(b.textContent));
  function jump(index) {
    cloudClock = index * SEG;
    setPlaying(false);
  }
  trial.onchange = () => jump(Number(trial.value));
  seek.oninput = () => jump(Number(trial.value) + Number(seek.value));

  // The spout is stationary in the left camera. Feather its outline once
  // in crop coordinates, then composite only over the decoded Tongue view.
  function spoutMask([x, y, size]) {
    const mask = document.createElement('canvas');
    mask.width = mask.height = 320;
    const ctx = mask.getContext('2d');
    ctx.scale(320 / size, 320 / size);
    ctx.translate(-x, -y);
    // Blend into the dark background beyond the blurred edges of the spout.
    const background = ctx.createLinearGradient(0, 95, 0, 137);
    background.addColorStop(0, '#171717');
    background.addColorStop(1, '#101010');
    ctx.fillStyle = background;
    ctx.beginPath();
    ctx.moveTo(0, 124);
    ctx.quadraticCurveTo(34, 91, 39, 94);
    ctx.quadraticCurveTo(50, 98, 59, 116);
    ctx.quadraticCurveTo(63, 123, 47, 146);
    ctx.lineTo(0, 146);
    ctx.closePath();
    ctx.fill();
    const soft = document.createElement('canvas');
    soft.width = soft.height = 320;
    const blend = soft.getContext('2d');
    blend.filter = 'blur(6px)';
    blend.drawImage(mask, -8, 0, 328, 328);
    blend.drawImage(mask, -8, 0, 328, 328);
    return soft;
  }
  let tubeMask;
  function detail(index) {
    if (!motion || index === previous) return;
    const step = index % 10, start = index - step;
    previous = index;
    trial.value = start;
    seek.value = step;
    element('time').value = (step * SEG).toFixed(1) + ' s';
    const dest = [0, 0, 320, 320];
    if (region === 'Tongue') {
      const [x, y, size] = motion.Tongue.box;
      const crop = [x, y + 320 * index, size, size];
      video.drawImage(recorded, ...crop, ...dest);
      render.drawImage(decodedViews, ...crop, ...dest);
      if (!tubeMask) tubeMask = spoutMask(motion.Tongue.box);
      render.drawImage(tubeMask, 0, 0);
    } else {
      // Match tools/build_decoding_paws.py in the right half of the decoded sheet.
      const size = rightPaws.naturalWidth;
      video.drawImage(rightPaws, 0, size * index, size, size, ...dest);
      render.drawImage(decodedViews, 320 + 50, 320 * index + 114, size, size, ...dest);
    }
    model.setFrame(index, false);
    model.render();
    model.dirty = false;
  }
  function initDetail() {
    model.setSession(data, 0);
    const tongueButton = fig.querySelector('#dec-parts button[disabled]');
    loadClip('static/data/dec-mouth.json?v=4').then(clip => {
      if (clip.frames.length !== nF || clip.frames.some(({info}, i) =>
        info.trial !== data.frames[i].info.trial || info.bin !== data.frames[i].info.bin)) {
        throw new Error('Mismatched mouth frames');
      }
      mouthClip = clip;
      tongueButton.disabled = false;
    }).catch(err => {
      tongueButton.title = 'Mouth reconstruction unavailable';
      console.warn(err);
    });
    data.meta.frames.forEach((frame,i) => {
      if (!frame.bin) trial.add(new Option('Trial ' + frame.trial, i));
    });
    Promise.all([fetch('static/data/dec-motion.json?v=2').then(r => r.json()), recorded.decode(), rightPaws.decode()])
      .then(([series]) => { motion = series; selectRegion(region); })
      .catch(() => { element('video').parentElement.textContent = 'Could not load the recorded comparison.'; });
  }

  function drawAll() {
    var frameIndex = Math.floor(cloudClock / SEG + 1e-9) % nF;
    if (!document.getElementById("decoding").hidden) detail(frameIndex);
    if (inputFrame !== frameIndex) {
      inputFrame = frameIndex;
      sheets.forEach(function (im) { im.style.transform = 'translateY(' + (-100 * (frameIndex + 2 / 320) / nF) + '%)'; });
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
    playBtns.forEach(function (b) {
      b.setAttribute('aria-pressed', on); b.setAttribute('aria-label', on ? 'Pause' : 'Play');
    });
    if (on) kick(); else if (data) drawAll();
  }
  playBtns.forEach(function (b) { b.addEventListener('click', function () { setPlaying(!playing); }); });

  var visible = true, raf = 0, last = null;
  function frame(now) {
    raf = 0;
    if (!playing || !visible || document.hidden) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    if (!document.getElementById("decoding").hidden) dt *= Number(rate.value);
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
    // the rows are observed too, so a paused row is drawn when its tab opens
    var resize = new ResizeObserver(function () { if (data) drawAll(); });
    resize.observe(fig);
    fig.querySelectorAll('.loop-row').forEach(function (row) { resize.observe(row); });
  }

  // The overlay format is defined in build_teaser_noses.py.
  async function loadNose(clip) {
    var url = clip.meta.file.replace('.bin', '_nose.bin') + '?v=6';
    var response = await fetch(url);
    if (!response.ok) throw new Error('Nose overlay ' + response.status);
    var buffer = await response.arrayBuffer();
    var header = new Uint32Array(buffer, 0, 3);
    var count = header[2];
    if (header[0] !== clip.meta.version || header[1] !== clip.n || buffer.byteLength !== 12 + count * 7) {
      throw new Error('Mismatched nose overlay');
    }
    var rows = new Int16Array(buffer, 12, count * 3);
    var weights = new Uint8Array(buffer, 12 + count * 6, count);
    var depths = new Float32Array(clip.n);
    var lateral = new Float32Array(clip.n);
    var shade = new Float32Array(clip.n);
    for (var i = 0; i < count; i++) {
      var id = rows[3 * i];
      if (id < 0 || id >= clip.meta.rig_start) throw new Error('Invalid nose index');
      lateral[id] = rows[3 * i + 2] * clip.meta.scale;
      shade[id] = weights[i];
      depths[id] = rows[3 * i + 1] * clip.meta.scale;
    }
    return { depth: depths, shade: shade, lateral: lateral };
  }

  function enableNoses(overlays) {
    views.forEach(function (v, i) { v.noseOverlay = overlays[i]; });
    drawAll();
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
  Promise.all([loadClip(SPIKE_URL), loadClip(VIDEO_URL), neuralP].concat(
    sheets.map(function (im) { return im.decode(); }))).then(function (res) {
    nF = res[0].frames.length;
    if (nF !== res[1].frames.length || nF < 2 ||
        sheets.some(function (im) { return im.naturalHeight * 2 !== im.naturalWidth * nF; })) {
      throw new Error('Mismatched cloud and camera frames');
    }
    // Place the tread under the paws in the rotating Encoding view only.
    var enc = res[1], lift = Math.round(.11 / enc.meta.scale), forward = Math.round(.04 / enc.meta.scale);
    // Turn the wheel inward around the same contact point as the paw views.
    var angle = 7 * Math.PI / 180, c = Math.cos(angle), s = Math.sin(angle);
    var x0 = .14 / enc.meta.scale, z0 = -.33 / enc.meta.scale;
    var right = Math.round(.16 / enc.meta.scale);
    enc.frames.forEach(function (frame) {
      var xyz = frame.xyz.slice();
      for (var i = 3 * enc.meta.wheel_start; i < xyz.length; i += 3) {
        var x = xyz[i] - x0, z = xyz[i+2] - z0;
        xyz[i] = Math.round(x0 + x*c + z*s + right);
        xyz[i+1] += lift;
        xyz[i+2] = Math.round(z0 - x*s + z*c + forward);
      }
      frame.xyz = xyz;
    });
    views.forEach(function (v, i) { v.setSession(res[i], 0); });
    neural = unpack(res[2]);
    if (['decode', 'encode'].some(function (row) {
      return Math.abs(neural[row].n_bins / neural.fps - nF * SEG) > 1e-6;
    })) throw new Error('Mismatched activity');
    data = res[0];
    initDetail();
    status.hidden = true;
    drawAll();
    setPlaying(playing);
    Promise.all(res.slice(0, 2).map(loadNose)).then(enableNoses).catch(function (err) {
      console.warn('Using original teaser clouds', err);
    });
  }).catch(function (err) {
    console.error(err);
    status.textContent = 'Could not load the reconstruction (serve the page over http).';
  });
});
