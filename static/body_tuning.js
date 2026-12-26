/* Interactive "neurons tuned to body parts" panel in the encoding tab (Mouse A).
 *
 * Click a body part on the 3D mouse: its neurons light up in the PCA scatter and their firing
 * rates play next to the movement of that part. Click a neuron: the mouse is colored by that
 * neuron's tuning and its recorded and predicted rates are drawn.
 *
 * Data: static/data/body_tuning.json, written by tools/build_body_tuning.py. The cloud uses
 * the same session as the Encoding animation.
 */
(function () {
  'use strict';
  var root = document.getElementById('body-tuning');
  if (!root || !window.SableCloud) return;
  var $ = function (name) { return document.getElementById('bt-' + name); };
  var Cloud = window.SableCloud;
  var COLORS = {
    'left paw': [255, 206, 110], 'right paw': [246, 138, 66], tongue: [255, 88, 104], whiskers: [82, 208, 190],
    nose: [200, 218, 88], eyes: [255, 158, 216], ears: [92, 190, 104]
  };
  // the ear is tracked in the left camera only
  var NAMES = { 'left paw': 'Left paw', 'right paw': 'Right paw', tongue: 'Tongue', whiskers: 'Whiskers', nose: 'Nose', eyes: 'Eye', ears: 'Left ear' };
  var BOTH = -2;          // group of the neurons that follow both paws alike
  var SEG = 0.1;          // seconds per cloud frame
  var TOP = 5;            // neurons drawn in the activity panel
  var CYCLE = 8;          // seconds per part until the visitor interacts (two loops of the clip)
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  var data, view, labels, ranks = [], clip, mouth, pawClip;
  var part = 1, neuron = -1, hoverPart = -1, hoverNeuron = -1;
  var clock = 0, touched = false, cycleClock = 0;
  var spin = { yaw: 0.6, pitch: 0.3 };
  var projected = [];
  var mouse = $('mouse'), pca = $('pca'), rates = $('rates');

  function b64(str) {
    var bin = atob(str), out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function rgba(c, a) { return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')'; }
  function colorOf(j) { return COLORS[data.parts[j]]; }
  function isPaw(j) { return j === 0 || j === 1; }
  function groupColor(g) { return g === BOTH ? [250, 172, 88] : colorOf(g); }
  function fit(cv) {
    var w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (w && h && (cv.width !== w || cv.height !== h)) { cv.width = w; cv.height = h; }
    return w && h;
  }
  // value of a 0..1 trace at the playback clock; trials are separate, so never mix two of them
  function sample(trace, row) {
    var t = clock / data.bin - 0.5, k = data.trial_bins;
    var trial = Math.min(data.n_bins / k - 1, Math.floor(clock / data.bin / k));
    var a = Math.max(trial * k, Math.min(trial * k + k - 1, Math.floor(t)));
    var b = Math.min(trial * k + k - 1, a + 1), u = Math.max(0, Math.min(1, t - a));
    return (trace[row * data.n_bins + a] * (1 - u) + trace[row * data.n_bins + b] * u) / 255;
  }

  /* ---------- mouse ---------- */
  function projector() {
    var cy = Math.cos(view.yaw), sy = Math.sin(view.yaw), cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    var w = mouse.width, h = mouse.height, f = Math.min(w, h) * 1.05 * view.zoom, p = view.pivot;
    return function (i) {
      var x = view.cur[3 * i] - p[0], y = view.cur[3 * i + 1] - p[1], z = view.cur[3 * i + 2] - p[2];
      var x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
      var y2 = y * cp - z1 * sp, d = 5.4 - (y * sp + z1 * cp);
      return [w / 2 + f * x1 / d, h / 2 - f * y2 / d, d];
    };
  }
  // how strongly each part is colored now
  function partWeights() {
    return data.parts.map(function (_, j) {
      if (neuron >= 0) return data.tuning[neuron][j];
      if (j === part) return 1;
      return j === hoverPart ? 0.55 : 0;
    });
  }
  function paintFace() {
    var name = data.parts[part];
    var ids = mouth.frames[view.frameIdx].info.face[name];
    if (!ids) return;
    var at = projector(), ctx = view.ctx;
    var radius = Math.max(1.05 * dpr, Math.min(mouse.width, mouse.height) / 121);
    if (name !== 'tongue') radius *= 0.82;
    ctx.fillStyle = rgba(colorOf(part), name === 'tongue' ? 1 : 0.86);
    ctx.beginPath();
    ids.forEach(function (id) {
      var q = at(id);
      ctx.moveTo(q[0] + radius, q[1]);
      ctx.arc(q[0], q[1], radius, 0, Math.PI * 2);
    });
    ctx.fill();
  }
  function paintParts() {
    var ctx = view.ctx, at = projector(), weights = partWeights();
    var r = (view.fade ? 2.1 : 1.05) * dpr, w = mouse.width, h = mouse.height;
    for (var i = 0; i < labels.length; i++) {
      var j = labels[i] - 1;
      if (j < 0 || !weights[j] || view.lum[i] < 16) continue;
      // The mouth region is clickable, but is not a segmented tongue.
      if (j === 2) continue;
      var q = at(i), x = Math.round(q[0]), y = Math.round(q[1]);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      var gap = q[2] - view.zbuf[y * w + x];
      if (gap >= 0.07) continue;
      var alpha = Math.min(1, (0.07 - gap) / 0.04) * (view.fade ? view.fade[i] : 1);
      ctx.fillStyle = rgba(colorOf(j), alpha * (0.25 + 0.75 * weights[j]) * (0.55 + 0.45 * Math.min(1, view.lum[i] / 110)));
      ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, 2 * Math.PI); ctx.fill();
    }
  }
  // the front-most labelled point near the pointer
  function pickPart(e) {
    if (view.data === mouth) return -1;
    var box = mouse.getBoundingClientRect(), mx = (e.clientX - box.left) * dpr, my = (e.clientY - box.top) * dpr;
    var at = projector(), reach = (e.pointerType === 'touch' ? 20 : 12) * dpr, best = -1, score = 1e9;
    for (var i = 0; i < labels.length; i++) {
      if (labels[i] > partCount || !labels[i] || view.lum[i] < 16) continue;
      var q = at(i), gap = Math.hypot(q[0] - mx, q[1] - my);
      if (gap > reach) continue;
      var x = Math.max(0, Math.min(mouse.width - 1, Math.round(q[0])));
      var y = Math.max(0, Math.min(mouse.height - 1, Math.round(q[1])));
      if (q[2] > view.zbuf[y * mouse.width + x] + 0.05) continue;
      if (gap < score) { score = gap; best = labels[i] - 1; }
    }
    return best;
  }

  /* ---------- neurons ---------- */
  function drawPca() {
    if (!fit(pca)) return;
    var ctx = pca.getContext('2d'), w = pca.width, h = pca.height, f = Math.min(w * 1.91, h * 2.12);
    var cy = Math.cos(spin.yaw), sy = Math.sin(spin.yaw), cp = Math.cos(spin.pitch), sp = Math.sin(spin.pitch);
    function at(v) {
      var x = v[0] * cy + v[2] * sy, z = -v[0] * sy + v[2] * cy, y = v[1] * cp - z * sp, d = 4.4 - (v[1] * sp + z * cp);
      return [w / 2 + f * x / d, h / 2 - f * y / d, d];
    }
    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = dpr; ctx.font = 10 * dpr + 'px Inter, sans-serif'; ctx.textAlign = 'center';
    // a small axis triad that turns with the points, fixed in the corner
    var ox = 30 * dpr, oy = h - 30 * dpr, len = 17 * dpr;
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(function (v, i) {
      var x = v[0] * cy + v[2] * sy, y = v[1] * cp - (-v[0] * sy + v[2] * cy) * sp;
      ctx.strokeStyle = '#5b6070'; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + len * x, oy - len * y); ctx.stroke();
      ctx.fillStyle = '#9297a5'; ctx.fillText('PC' + (i + 1), ox + 1.5 * len * x, oy - 1.5 * len * y + 3 * dpr);
    });
    projected = data.xyz.map(function (v, i) { return at(v).concat(i); });
    projected.slice().sort(function (a, b) { return b[2] - a[2]; }).forEach(function (q) {
      var i = q[3], g = data.group[i], size = 5.7 / q[2] * 2 * dpr, both = g === BOTH && isPaw(part), lit = neuron < 0 && (g === part || both);
      if (both && lit) size *= 0.75;
      ctx.beginPath();
      if (lit) {
        // glow with the neuron's firing rate at this moment
        var v = sample(data.recorded, i);
        ctx.fillStyle = rgba(groupColor(g), 0.31 * v); ctx.arc(q[0], q[1], size * (0.8 + 1.1 * v), 0, 7); ctx.fill();
        ctx.beginPath(); ctx.fillStyle = rgba(groupColor(g), (both ? 0.43 : 0.63) + 0.45 * v); ctx.arc(q[0], q[1], size * (0.6 + 0.4 * v), 0, 7);
      } else {
        ctx.fillStyle = g === -1 ? 'rgba(146,151,165,.33)' : rgba(groupColor(g), 0.43); ctx.arc(q[0], q[1], size * 0.55, 0, 7);
      }
      ctx.fill();
      if (i === neuron || i === hoverNeuron) {
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.arc(q[0], q[1], size * 1.9, 0, 7); ctx.stroke();
        if (i === neuron) { ctx.fillStyle = g === -1 ? '#fff' : rgba(groupColor(g), 1); ctx.beginPath(); ctx.arc(q[0], q[1], size * 1.2, 0, 7); ctx.fill(); }
      }
    });
  }
  function pickNeuron(e) {
    var box = pca.getBoundingClientRect(), mx = (e.clientX - box.left) * dpr, my = (e.clientY - box.top) * dpr;
    var best = -1, score = (e.pointerType === 'touch' ? 18 : 9) * dpr;
    projected.forEach(function (q) {
      var gap = Math.hypot(q[0] - mx, q[1] - my);
      if (gap < score) { score = gap; best = q[3]; }
    });
    return best;
  }

  /* ---------- movement and firing rates ---------- */
  // Reserve space between nonconsecutive trials without covering any bins.
  function binWidth(box) {
    return (box.w - (data.n_bins / data.trial_bins - 1) * 9 * dpr) / data.n_bins;
  }
  function binX(box, bin) {
    return box.x + bin * binWidth(box) + Math.floor(bin / data.trial_bins) * 9 * dpr;
  }
  function trace(ctx, values, row, box, color, width) {
    var k = data.trial_bins;
    ctx.strokeStyle = color; ctx.lineWidth = width * dpr; ctx.lineJoin = 'round';
    for (var t = 0; t < data.n_bins; t += k) {
      ctx.beginPath();
      for (var b = 0; b < k; b++) {
        var x = binX(box, t + b + 0.5), y = box.y + box.h * (1 - values[row * data.n_bins + t + b] / 255);
        if (b) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
  }
  function drawRates() {
    if (!fit(rates)) return;
    var ctx = rates.getContext('2d'), w = rates.width, h = rates.height, pad = 10 * dpr, line = 15 * dpr;
    var shown = neuron >= 0 ? Math.max(0, data.group[neuron] >= 0 ? data.group[neuron] : best(neuron)) : part;
    var color = colorOf(shown), x = pad, W = w - 2 * pad;
    ctx.clearRect(0, 0, w, h);
    ctx.font = '600 ' + 10.5 * dpr + 'px Inter, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    var top = { x: x, y: pad + line, w: W, h: h * 0.2 };
    ctx.fillStyle = rgba(color, 1); ctx.fillText(NAMES[data.parts[shown]] + ' movement', x, pad + 8 * dpr);
    trace(ctx, data.movement, shown, top, rgba(color, 1), 1.8);
    var y = top.y + top.h + 12 * dpr + line, low = { x: x, y: y, w: W, h: h - y - pad - line };
    ctx.fillStyle = '#ececf1';
    if (neuron >= 0) {
      ctx.fillText('Recorded', x, y - 6 * dpr);
      var shift = ctx.measureText('Recorded').width + 12 * dpr;
      ctx.fillStyle = rgba(color, 1); ctx.fillText('Predicted from movement', x + shift, y - 6 * dpr);
      trace(ctx, data.recorded, neuron, low, 'rgba(236,236,241,.85)', 1.3);
      trace(ctx, data.predicted, neuron, low, rgba(color, 1), 2);
    } else {
      var rows = ranks[part], rh = Math.min(low.h / rows.length, 22 * dpr), cw = binWidth(low);
      var heading = 'Firing rates of the ' + rows.length + ' most tuned neurons';
      if (ctx.measureText(heading).width > W) {
        ctx.fillText('Firing rates of the ' + rows.length, x, y - 6 * dpr, W);
        low.y += line; low.h -= line;
        rh = Math.min(rh, low.h / rows.length);
        ctx.fillText('most tuned neurons', x, low.y - 6 * dpr, W);
      } else {
        ctx.fillText(heading, x, y - 6 * dpr);
      }
      rows.forEach(function (n, r) {
        for (var b = 0; b < data.n_bins; b++) {
          ctx.fillStyle = rgba(color, 0.04 + 0.96 * data.recorded[n * data.n_bins + b] / 255);
          ctx.fillRect(binX(low, b), low.y + r * rh, cw + 0.5, rh - dpr);
        }
      });
    }
    ctx.fillStyle = '#9297a5'; ctx.font = 10 * dpr + 'px Inter, sans-serif';
    ctx.fillText(neuron >= 0 ? 'Peak ' + Math.round(data.peak_hz[neuron]) + ' Hz' : '4 one-second trials', x, h - 7 * dpr);
    ctx.textAlign = 'right'; ctx.fillText(clock.toFixed(1) + ' s', w - pad, h - 7 * dpr);
    ctx.fillStyle = '#fff';
    [top, low].forEach(function (box) { ctx.fillRect(binX(box, clock / data.bin) - 0.75 * dpr, box.y, 1.5 * dpr, box.h); });
  }
  var partCount = root.querySelectorAll('[data-part]').length;
  function best(n) { return data.tuning[n].indexOf(Math.max.apply(null, data.tuning[n])); }

  /* ---------- state ---------- */
  function select(j, n) {
    var close = ['tongue', 'whiskers', 'nose'].includes(data.parts[j]) && n == null;
    var paw = isPaw(j) && n == null;
    var next = paw ? pawClip : close ? mouth : clip;
    view.pivot = paw ? [0.02, -0.43, -0.1] : close ? [-0.5, -0.18, 0] : [0.02, -0.1, -0.05];
    view.zoom = paw ? 5.8 : close ? mouth.meta.zoom : 3.6;
    view.pointScale = paw ? view.zoom / 2.55 : 1;
    view.setPointTint(paw ? labels : null, j + 1, paw && colorOf(j).map(function (c) { return Math.round(0.75 * c + 0.25 * 255); }));
    view.yaw = close ? 0.19 : 0;
    view.pitch = paw ? -0.12 : close ? -0.08 : -0.24;
    if (view.data !== next || (!paw && view.fade)) {
      view.fade = null;
      view.setSession(next, view.frameIdx);
    }
    part = j; neuron = n == null ? -1 : n;
    root.querySelectorAll('[data-part]').forEach(function (b) {
      b.setAttribute('aria-pressed', neuron < 0 && +b.dataset.part === part);
    });
    $('about').textContent = close ? 'left camera' : neuron < 0 ? '' : 'colored by tuning';
    $('which').textContent = neuron < 0 ? 'recorded' : 'one neuron';
    draw();
  }
  function touch() { touched = true; }
  function draw() {
    if (!data) return;
    var t = clock / SEG, frame = Math.floor(t);
    if (isPaw(part) && neuron < 0) {
      // Never interpolate between separate recording trials.
      var next = frame + 1;
      if (next >= clip.frames.length || clip.frames[next].info.trial !== clip.frames[frame].info.trial) next = frame;
      view.setBlend(frame, next, t - frame);
    } else {
      view.setFrame(frame, false);
    }
    view.render(); view.dirty = false;
    drawPca(); drawRates();
  }

  function bindClick(cv, onClick, onHover) {
    var down = null;
    cv.addEventListener('pointerdown', function (e) { down = { x: e.clientX, y: e.clientY, moved: false }; touch(); });
    cv.addEventListener('pointermove', function (e) {
      if (down) {
        var dx = e.clientX - down.x, dy = e.clientY - down.y;
        if (down.moved || Math.hypot(dx, dy) > 4) { down.moved = true; }
        return;
      }
      onHover(e);
    });
    cv.addEventListener('pointerup', function (e) { if (down && !down.moved) onClick(e); down = null; });
    cv.addEventListener('pointercancel', function () { down = null; });
    cv.addEventListener('pointerleave', function () { hoverPart = hoverNeuron = -1; });
  }
  function bind() {
    bindClick(mouse, function (e) { var j = pickPart(e); if (j >= 0) select(j); }, function (e) {
      hoverPart = pickPart(e); mouse.style.cursor = hoverPart >= 0 ? 'pointer' : 'default';
    });
    bindClick(pca, function (e) {
      var n = pickNeuron(e);
      if (n >= 0) select(best(n), n); else if (neuron >= 0) select(part < partCount ? part : 1);
    }, function (e) { hoverNeuron = pickNeuron(e); pca.style.cursor = hoverNeuron >= 0 ? 'pointer' : 'default'; });
    root.querySelectorAll('[data-part]').forEach(function (b) {
      b.addEventListener('click', function () { touch(); select(+b.dataset.part); });
    });
  }

  /* ---------- playback ---------- */
  var last = null, raf = 0, visible = false;
  function tick(now) {
    raf = 0;
    if (!visible || document.hidden || !mouse.clientWidth) { last = null; return; }
    var dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000); last = now;
    // Pause over a neuron so it stays under the pointer while selecting it.
    if (hoverNeuron < 0) spin.yaw += dt * 0.14;
    clock = (clock + dt) % (data.n_bins * data.bin);
    if (!touched) {
      cycleClock += dt;
      if (cycleClock > CYCLE) { cycleClock = 0; select((part + 1) % partCount); }
    }
    draw();
    raf = requestAnimationFrame(tick);
  }
  function kick() {
    if (!data || !visible || raf) return;
    if (reduced) draw(); else raf = requestAnimationFrame(tick);
  }

  function json(url) { return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); }); }

  // Store the matched samples in existing paw slots, leaving all other
  // points and the shared encoding session untouched.
  function trackedFrames(source, tracks) {
    var counts = [480, 360], slots = [[], []];
    labels.forEach(function (label, i) {
      if (isPaw(label - 1)) slots[label - 1].push(i);
    });
    var pawIds = slots[0].slice(0, counts[0]).concat(slots[1].slice(0, counts[1]));
    if (tracks.length !== 4 * pawIds.length * source.frames.length) throw new Error('Mismatched paw clip');
    return source.frames.map(function (frame, k) {
      var xyz = frame.xyz.slice(), lum = frame.lum.slice();
      slots.forEach(function (ids) { ids.forEach(function (i) { lum[i] = 0; }); });
      pawIds.forEach(function (i, j) {
        var offset = 4 * (k * pawIds.length + j);
        xyz.set(tracks.subarray(offset, offset + 3), 3*i);
        lum[i] = tracks[offset + 3];
      });
      return Object.assign({}, frame, { xyz: xyz, lum: lum });
    });
  }

  // Filter jitter only where the same sample stays on a nearby surface.
  // Keep the recorded motion at occlusions, fast movements and trial cuts.
  function smoothBody(source) {
    var limit = Math.pow(0.065 / source.meta.scale, 2);
    return source.frames.map(function (frame, k, frames) {
      var xyz = frame.xyz.slice(), lum = frame.lum.slice();
      [frames[k - 1], frames[k + 1]].forEach(function (neighbor) {
        if (!neighbor || neighbor.info.trial !== frame.info.trial) return;
        for (var i = 0; i < labels.length; i++) {
          if (frame.lum[i] < 16 || neighbor.lum[i] < 16) continue;
          var j = 3 * i, a = frame.xyz, b = neighbor.xyz;
          var dx = b[j] - a[j], dy = b[j+1] - a[j+1], dz = b[j+2] - a[j+2];
          var distance2 = dx*dx + dy*dy + dz*dz;
          if (distance2 >= limit) continue;
          var weight = 0.2 * (1 - distance2 / limit);
          xyz[j] += Math.round(weight * dx);
          xyz[j+1] += Math.round(weight * dy);
          xyz[j+2] += Math.round(weight * dz);
          lum[i] += Math.round(weight * (neighbor.lum[i] - frame.lum[i]));
        }
      });
      // Average local motion corrections, not positions, to retain the surface shape.
      var cells = new Map(), size = 0.04 / source.meta.scale;
      var keys = new Int32Array(labels.length);
      for (var i = 0; i < labels.length; i++) {
        if (lum[i] < 16) continue;
        var j = 3*i, a = frame.xyz;
        var key = Math.floor(a[j]/size) + 256*Math.floor(a[j+1]/size) + 65536*Math.floor(a[j+2]/size);
        keys[i] = key;
        var cell = cells.get(key);
        if (!cell) cells.set(key, cell = [0, 0, 0, 0]);
        for (var d = 0; d < 3; d++) cell[d] += xyz[j+d] - a[j+d];
        cell[3]++;
      }
      for (var i = 0; i < labels.length; i++) {
        if (lum[i] < 16) continue;
        var cell = cells.get(keys[i]);
        for (var d = 0; d < 3; d++) {
          var j = 3*i+d;
          xyz[j] += Math.round(0.5 * (cell[d]/cell[3] - (xyz[j] - frame.xyz[j])));
        }
      }
      return Object.assign({}, frame, { xyz: xyz, lum: lum });
    });
  }

  function start() {
    Promise.all([json('static/data/body_tuning.json?v=3'), json('static/data/teaser_video.json?v=16').then(Cloud.loadSession), json('static/data/enc-mouth.json?v=9').then(Cloud.loadSession),
      fetch('static/data/paw_tracks.bin?v=1').then(function (r) { return r.arrayBuffer(); })]).then(function (res) {
      data = res[0]; clip = res[1]; mouth = res[2];
      if (mouth.frames.length !== clip.frames.length || mouth.frames.some(function (f, i) {
        var ref = clip.frames[i].info;
        return f.info.trial !== ref.trial || f.info.bin !== ref.bin;
      })) throw new Error('Mouth frames do not match the encoding trials');
      ['recorded', 'predicted', 'movement'].forEach(function (k) { data[k] = b64(data[k]); });
      labels = b64(data.cloud_labels);
      if (labels.length !== clip.meta.rig_start) throw new Error('Body part labels do not match the cloud');
      // The front camera uses the original samples across the paw/forelimb boundary.
      pawClip = Object.assign({}, clip, { frames: smoothBody(clip) });
      // Keep the neuron viewer's point sizing local to this panel.
      clip = Object.assign({}, clip, { frames: trackedFrames(clip, new Int16Array(res[3])), meta: Object.assign({}, clip.meta, { session: 'neuron-mouse' }) });
      data.parts.forEach(function (_, j) {
        ranks[j] = data.group.map(function (g, i) { return i; }).filter(function (i) { return data.group[i] === j; })
          .sort(function (a, b) { return data.drop[b] - data.drop[a]; }).slice(0, TOP);
      });
      view = new Cloud.View(mouse, { interactive: false, spin: false, yaw: 0, pitch: -0.24, pivot: [0.02, -0.1, -0.05], zoom: 3.6, discrete: true });
      mouse.style.cursor = pca.style.cursor = 'default';
      mouse.style.touchAction = pca.style.touchAction = 'pan-y';
      var render = view.render;
      view.render = function () {
        render.call(view);
        if (view.zbuf && mouse.width) {
          if (view.data === mouth) paintFace(); else if (!view.pointTint) paintParts();
        }
      };
      view.setSession(clip, 0);

      $('status').hidden = true;
      bind(); select(1); kick();
    }).catch(function (err) { console.error(err); $('status').textContent = 'Could not load the neurons.'; });
  }
  // load only when the panel comes near the screen
  var started = false;
  new IntersectionObserver(function (es) {
    visible = es[es.length - 1].isIntersecting;
    if (visible && !started) { started = true; start(); }
    kick();
  }, { rootMargin: '200px' }).observe(root);
  document.addEventListener('visibilitychange', kick);
  if (reduced && 'ResizeObserver' in window) new ResizeObserver(function () { draw(); }).observe(root);
})();
