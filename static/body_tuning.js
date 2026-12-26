/* Interactive "neurons tuned to body parts" panel in the encoding tab (Mouse A).
 *
 * Click a body part on the 3D mouse: its neurons light up in the PCA scatter and their firing
 * rates play next to the movement of that part. Clicking a neuron opens its body-part view and rate traces.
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
  var data, view, labels, ranks = [], clip, mouth, pawClip, pawSlots;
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
    // Keep the original neuron IDs for rate lookup and use the same points for hit testing.
    projected = [];
    data.xyz.forEach(function (v, i) {
      var group = data.group[i];
      if (group === -1 || data.parts[group] === 'eyes') return;
      projected.push(at(v).concat(i));
    });
    projected.slice().sort(function (a, b) { return b[2] - a[2]; }).forEach(function (q) {
      var i = q[3], g = data.group[i], size = 7.2 / q[2] * 2 * dpr, both = g === BOTH && isPaw(part), lit = neuron < 0 && (g === part || both);
      if (both && lit) size *= 0.75;
      ctx.beginPath();
      if (lit) {
        // glow with the neuron's firing rate at this moment
        var v = sample(data.recorded, i);
        ctx.fillStyle = rgba(groupColor(g), 0.35 * v); ctx.arc(q[0], q[1], size * (0.8 + 1.1 * v), 0, 7); ctx.fill();
        ctx.beginPath(); ctx.fillStyle = rgba(groupColor(g), (both ? 0.52 : 0.70) + 0.45 * v); ctx.arc(q[0], q[1], size * (0.6 + 0.4 * v), 0, 7);
      } else {
        ctx.fillStyle = rgba(groupColor(g), 0.55); ctx.arc(q[0], q[1], size * 0.55, 0, 7);
      }
      ctx.fill();
      if (i === neuron || i === hoverNeuron) {
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.arc(q[0], q[1], size * 1.9, 0, 7); ctx.stroke();
        if (i === neuron) { ctx.fillStyle = rgba(groupColor(g), 1); ctx.beginPath(); ctx.arc(q[0], q[1], size * 1.2, 0, 7); ctx.fill(); }
      }
    });
    ctx.lineWidth = dpr; ctx.font = 10 * dpr + 'px Inter, sans-serif'; ctx.textAlign = 'center';
    // a small axis triad that turns with the points, fixed in the corner
    var ox = 38 * dpr, oy = h - 29 * dpr, len = 15 * dpr;
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(function (v, i) {
      var x = v[0] * cy + v[2] * sy, y = v[1] * cp - (-v[0] * sy + v[2] * cy) * sp;
      ctx.strokeStyle = '#5b6070'; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + len * x, oy - len * y); ctx.stroke();
      var label = 'PC' + (i + 1), tx = ox + 1.5 * len * x;
      var ty = oy - (i === 1 ? 1.5 : 2.2) * len * y + 3 * dpr;
      ctx.strokeStyle = '#000'; ctx.lineWidth = 2 * dpr; ctx.strokeText(label, tx, ty);
      ctx.lineWidth = dpr; ctx.fillStyle = '#adb3c2'; ctx.fillText(label, tx, ty);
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
  function trialGap(box) { return Math.min(18 * dpr, box.w * 0.08); }
  function binWidth(box) {
    return (box.w - (data.n_bins / data.trial_bins - 1) * trialGap(box)) / data.n_bins;
  }
  function binX(box, bin) {
    return box.x + bin * binWidth(box) + Math.floor(bin / data.trial_bins) * trialGap(box);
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
    var shown = part;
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
      var prediction = 'Predicted from 3D movement';
      if (shift + ctx.measureText(prediction).width > W) {
        shift = 0;
        low.y += line; low.h -= line;
      }
      ctx.fillStyle = rgba(color, 1);
      ctx.fillText(prediction, x + shift, low.y - 6 * dpr, W - shift);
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
    ctx.fillText('4 one-second trials', x, h - 7 * dpr);
    ctx.textAlign = 'right'; ctx.fillText(clock.toFixed(1) + ' s', w - pad, h - 7 * dpr);
    ctx.fillStyle = '#fff';
    [top, low].forEach(function (box) { ctx.fillRect(binX(box, clock / data.bin) - 0.75 * dpr, box.y, 1.5 * dpr, box.h); });
  }
  var partCount = root.querySelectorAll('[data-part]').length;
  function neuronPart(n) {
    var group = data.group[n];
    if (group >= 0 && group < partCount) return group;
    var scores = data.tuning[n].slice(0, group === BOTH ? 2 : partCount);
    return scores.indexOf(Math.max.apply(null, scores));
  }

  var PAW_YAW = -.78;

  // Reverse the apparent wheel angle around the tread under the
  // left paw. Keep the camera and the mouse in their original positions.
  function turnWheel(source) {
    // Turn the right edge seven degrees away from the viewer.
    var angle = -2 * PAW_YAW + 7 * Math.PI / 180;
    var c = Math.cos(angle), s = Math.sin(angle);
    var x0 = .14 / source.meta.scale;
    // Set the left pivot farther back to shift the rotated wheel screen-right.
    var z0 = -.33 / source.meta.scale;
    // Align the rotated tread with both paws using a fixed translation.
    var dx = .045 / source.meta.scale, dy = Math.round(.11 / source.meta.scale), dz = .10 / source.meta.scale;
    var frames = source.frames.map(function (frame) {
      var xyz = frame.xyz.slice();
      for (var i = 3 * source.meta.wheel_start; i < xyz.length; i += 3) {
        var x = xyz[i] - x0, z = xyz[i+2] - z0;
        xyz[i] = Math.round(x0 + x*c + z*s + dx);
        xyz[i+1] += dy;
        xyz[i+2] = Math.round(z0 - x*s + z*c + dz);
      }
      return Object.assign({}, frame, { xyz: xyz });
    });
    return Object.assign({}, source, { frames: frames });
  }

  function select(j, n) {
    var paw = isPaw(j), next = paw ? pawClip : mouth;
    view.pivot = paw ? [.1, -.31, -.1] : [-0.5, -0.18, 0];
    view.zoom = paw ? 6.1 : mouth.meta.zoom;
    view.pointScale = paw ? view.zoom / 3.05 : 1;
    view.setPointTint(paw ? labels : null, j + 1, paw && colorOf(j).map(function (c) { return Math.round(0.75 * c + 0.25 * 255); }));
    view.yaw = paw ? PAW_YAW : 0.19;
    view.pitch = paw ? -.23 : -0.08;
    if (view.data !== next || (!paw && view.fade)) {
      view.fade = null;
      view.setSession(next, view.frameIdx);
    }
    part = j; neuron = n == null ? -1 : n;
    root.querySelectorAll('[data-part]').forEach(function (b) {
      b.setAttribute('aria-pressed', +b.dataset.part === part);
    });
    $('about').textContent = paw ? '' : 'left camera';
    $('activity-title').textContent = neuron < 0 ? 'Neural activity' : 'Neural activity from 1 selected neuron';
    $('explore').querySelector('span').textContent = neuron < 0 ? 'Explore clusters' : 'Next cluster';
    $('which').hidden = neuron >= 0;
    $('which').textContent = neuron < 0 ? 'recorded' : '';
    draw();
  }
  function touch() { touched = true; }
  function draw() {
    if (!data) return;
    var t = clock / SEG, frame = Math.floor(t);
    if (isPaw(part)) {
      // Never interpolate between separate recording trials.
      var next = frame + 1;
      if (next >= clip.frames.length || clip.frames[next].info.trial !== clip.frames[frame].info.trial) next = frame;
      view.setBlend(frame, next, t - frame);
      blendPaws(frame, next, t - frame);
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
    var explore = $('explore');
    explore.disabled = false;
    if (!reduced) new IntersectionObserver(function (entries, observer) {
      if (!entries[0].isIntersecting) return;
      explore.classList.add("hint");
      observer.disconnect();
    }).observe(explore);
    explore.addEventListener('click', function () {
      explore.classList.remove("hint");
      touch();
      var group = neuron < 0 ? part : (part + 1) % partCount;
      select(group, ranks[group][0]);
    });
    bindClick(mouse, function (e) { var j = pickPart(e); if (j >= 0) select(j); }, function (e) {
      hoverPart = pickPart(e); mouse.style.cursor = hoverPart >= 0 ? 'pointer' : 'default';
    });
    bindClick(pca, function (e) {
      var n = pickNeuron(e);
      if (n >= 0) select(neuronPart(n), n); else if (neuron >= 0) select(part);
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

  // Preserve the original 3D samples and wheel, dropping the entire rig range.
  // Give each paw sample a stable extra slot for a local surface sample.
  function refinePaws(source) {
    var frames = smoothBody(source), scale = source.meta.scale;
    var body = source.meta.rig_start, wheel = source.meta.wheel_start;
    var ids = [];
    labels.forEach(function (label, i) {
      if (label === 1 || label === 2) ids.push(i);
    });
    var start = body + ids.length, n = start + source.n - wheel;
    var tint = new Uint8Array(start), viewId = new Uint8Array(n);
    tint.set(labels);
    viewId.set(source.viewId.subarray(0, body));
    viewId.set(source.viewId.subarray(wheel), start);
    ids.forEach(function (i, k) {
      tint[body+k] = labels[i];
      viewId[body+k] = source.viewId[i];
    });
    frames.forEach(function (frame) {
      var xyz = new Int16Array(3*n), lum = new Uint8Array(n);
      xyz.set(frame.xyz.subarray(0, 3*body));
      xyz.set(frame.xyz.subarray(3*wheel), 3*start);
      lum.set(frame.lum.subarray(0, body));
      lum.set(frame.lum.subarray(wheel), start);
      // The opposite camera also sees the lifted left paw below the chest.
      // Exclude its displaced duplicate before looking for neighbours.
      var visible = ids.filter(function (i) {
        if (viewId[i] && (labels[i] === 1 || xyz[3*i]*scale > 0)) lum[i] = 0;
        return lum[i] >= 16;
      });
      // Use the largest connected component of each limb. A local weighted
      // centroid fills sparse regions without drawing lines between toes.
      var limit = Math.pow(.056 / scale, 2);
      var parent = new Int32Array(body), sizes = new Int32Array(body);
      function root(i) {
        while (parent[i] !== i) i = parent[i];
        return i;
      }
      visible.forEach(function (i) { parent[i] = i; sizes[i] = 1; });
      ids.forEach(function (i, k) {
        if (lum[i] < 16) return;
        var sx = 0, sy = 0, sz = 0, weight = 0;
        for (var m = 0; m < visible.length; m++) {
          var j = visible[m];
          if (labels[i] !== labels[j] || i === j) continue;
          var dx = xyz[3*j]-xyz[3*i], dy = xyz[3*j+1]-xyz[3*i+1], dz = xyz[3*j+2]-xyz[3*i+2];
          var dist = dx*dx + dy*dy + dz*dz;
          if (dist >= limit) continue;
          var a = root(i), b = root(j);
          if (a !== b) {
            if (sizes[a] < sizes[b]) { var swap = a; a = b; b = swap; }
            parent[b] = a;
            sizes[a] += sizes[b];
          }
          // Stable pair weights prevent regular rows of dots as the limb moves.
          var w = (1 - dist/limit) * (1 + (Math.imul(i*313+j, 2654435761) >>> 0)/1073741824);
          sx += dx*w; sy += dy*w; sz += dz*w; weight += w;
        }
        if (!weight) return;
        var dest = body+k;
        xyz[3*dest] = xyz[3*i]+sx/weight;
        xyz[3*dest+1] = xyz[3*i+1]+sy/weight;
        xyz[3*dest+2] = xyz[3*i+2]+sz/weight;
        lum[dest] = lum[i];
      });
      var largest = [0, 0, 0];
      visible.forEach(function (i) {
        largest[labels[i]] = Math.max(largest[labels[i]], sizes[root(i)]);
      });
      ids.forEach(function (i, k) {
        if (lum[i] >= 16 && sizes[root(i)] < largest[labels[i]]) lum[i] = lum[body+k] = 0;
      });
      frame.xyz = xyz;
      frame.lum = lum;
    });
    labels = tint;
    return { frames: frames, n: n, viewId: viewId,
      meta: Object.assign({}, source.meta, { n_points: n, rig_start: start, wheel_start: start }) };
  }

  // Pair equal-size spatial regions on consecutive paw surfaces. Repeated samples
  // coincide at recorded frames, so changes in density don't erase the paw.
  function matchRegions(a, b, left, right) {
    if (left.length === 1) {
      b.xyz.set(b.raw.subarray(3*right[0], 3*right[0]+3), 3*left[0]);
      b.lum[left[0]] = b.light[right[0]];
      return;
    }
    var axis = 0, widest = -1;
    for (var d = 0; d < 3; d++) {
      var lo = Infinity, hi = -Infinity;
      for (var k = 0; k < left.length; k++) {
        var v = a.xyz[3*left[k]+d];
        lo = Math.min(lo, v); hi = Math.max(hi, v);
      }
      if (hi-lo > widest) { widest = hi-lo; axis = d; }
    }
    left.sort(function (i,j) { return a.xyz[3*i+axis] - a.xyz[3*j+axis]; });
    right.sort(function (i,j) { return b.raw[3*i+axis] - b.raw[3*j+axis]; });
    var mid = left.length >> 1;
    matchRegions(a, b, left.slice(0, mid), right.slice(0, mid));
    matchRegions(a, b, left.slice(mid), right.slice(mid));
  }

  // A spatial split can put adjacent points on opposite sides of a partition.
  // Swap destinations when this shortens the two paths in squared 3D distance.
  function refineMatches(prev, frame, ids) {
    var a = prev.xyz, b = frame.xyz, light = frame.lum;
    for (var pass = 0; pass < 3; pass++) {
      var changed = false;
      for (var m = 0; m < ids.length; m++) {
        var i = 3*ids[m], best = -1, cost = 0;
        for (var n = m+1; n < ids.length; n++) {
          var j = 3*ids[n];
          var dot = (a[i]-a[j])*(b[i]-b[j]) + (a[i+1]-a[j+1])*(b[i+1]-b[j+1]) +
            (a[i+2]-a[j+2])*(b[i+2]-b[j+2]);
          if (dot < cost) { best = n; cost = dot; }
        }
        if (best < 0) continue;
        changed = true;
        var dest = ids[best], value = light[dest];
        light[dest] = light[ids[m]]; light[ids[m]] = value;
        for (var d = 0; d < 3; d++) {
          var tmp = b[i+d];
          b[i+d] = b[3*dest+d]; b[3*dest+d] = tmp;
        }
      }
      if (!changed) break;
    }
  }

  // Apply a symmetric filter in paw-relative coordinates. Subtracting the
  // mean correction keeps the recorded center trajectory and its timing.
  function smoothTracks(trial, ids, samples) {
    var raw = trial.map(function (f) { return f.xyz.slice(); });
    for (var k = 1; k < trial.length-1; k++) {
      if (!samples[k-1].length || !samples[k].length || !samples[k+1].length) continue;
      var mean = [0,0,0], corrections = new Float32Array(3*ids.length);
      ids.forEach(function (id, m) {
        for (var d = 0; d < 3; d++) {
          var j = 3*id+d;
          var delta = (raw[k-1][j] + raw[k+1][j] - 2*raw[k][j]) * 0.18;
          corrections[3*m+d] = delta;
          mean[d] += delta / ids.length;
        }
      });
      ids.forEach(function (id, m) {
        for (var d = 0; d < 3; d++) trial[k].xyz[3*id+d] += Math.round(corrections[3*m+d] - mean[d]);
      });
    }
  }

  // Estimate the wrist and tip from bands of points, not individual outliers.
  // Blend the two corrections down the limb so the wrist and toes can move
  // differently without separating. All coordinates remain in clip units.
  function stabilizeRightPaw(trial, ids) {
    var poses = trial.map(function (frame) {
      var xyz = frame.xyz;
      var order = ids.slice().sort(function (a,b) { return xyz[3*b+1] - xyz[3*a+1]; });
      var band = Math.max(1, Math.round(order.length * 0.1));
      return [order.slice(0, band), order.slice(-band)].map(function (points) {
        return [0,1,2].map(function (d) {
          return points.reduce(function (sum,i) { return sum + xyz[3*i+d]; }, 0) / band;
        });
      });
    });
    var wristHeight = poses.map(function (p) { return p[0][1]; }).sort(function (a,b) { return a-b; });
    var baseline = wristHeight[Math.floor(wristHeight.length/2)];
    trial.forEach(function (frame,k) {
      var pose = poses[k];
      var offsets = pose.map(function (anchor, end) {
        return anchor.map(function (x,d) {
          var delta = 0;
          [0.06, 0.24, 0.4, 0.24, 0.06].forEach(function (weight, j) {
            var index = Math.max(0, Math.min(poses.length-1, k+j-2));
            delta += weight * (poses[index][end][d] - x);
          });
          return delta;
        });
      });
      // When occlusion shortens the visible forelimb, extend the wrist
      // inward in proportion to the tilt of the visible limb.
      var loss = Math.max(0, baseline - pose[0][1] - offsets[0][1]);
      var length = Math.max(1, pose[0][1] - pose[1][1]);
      // Allow a small overlap at the wrist when the visible limb shortens.
      // Taper it out over the upper half so the lower paw keeps its trajectory.
      // During an inward swing the visible wrist edge trails the forelimb.
      // Use adjacent poses within this trial to ease it toward the joint.
      var before = poses[Math.max(0, k-1)][0][0];
      var after = poses[Math.min(poses.length-1, k+1)][0][0];
      var inward = Math.max(0, pose[0][0] - before, after - pose[0][0]);
      var tuck = Math.min(0.03 * length, 0.085 * inward);
      var overlap = Math.min(0.035 * length, Math.max(0.01 * length, 0.4 * loss + tuck));
      offsets[0][1] += loss;
      offsets[0][0] += loss * Math.min(0.65, Math.abs(pose[0][0] - pose[1][0]) / length);
      ids.forEach(function (id) {
        var j = 3*id;
        var t = (pose[0][1] - frame.xyz[j+1]) / Math.max(1, pose[0][1] - pose[1][1]);
        t = Math.max(0, Math.min(1, t));
        var wrist = Math.max(0, 1 - 2*t);
        var weight = wrist*wrist * (3 - 2*wrist);
        frame.xyz[j] += Math.round(tuck * weight);
        frame.xyz[j+1] += Math.round(overlap * weight);
        for (var d = 0; d < 3; d++) {
          frame.xyz[j+d] += Math.round((1-t)*offsets[0][d] + t*offsets[1][d]);
        }
      });
    });
  }

  // When the last observation is missing, the duplicated pose can cause a
  // sudden stop. Ease into it over the preceding two samples, keeping the
  // endpoint and the trial duration fixed.
  function easeMissingEnd(trial, ids) {
    var end = trial.length - 1;
    if (end < 3) return;
    var a = trial[end-3], b = trial[end-2], c = trial[end-1], d = trial[end];
    ids.forEach(function (i) {
      for (var j = 3*i; j < 3*i+3; j++) {
        var x = b.xyz[j], y = c.xyz[j];
        b.xyz[j] = Math.round(0.25*a.xyz[j] + 0.55*x + 0.20*y);
        c.xyz[j] = Math.round(0.25*x + 0.5*y + 0.25*d.xyz[j]);
      }
      var light = b.lum[i];
      b.lum[i] = Math.round((a.lum[i] + 2*light + c.lum[i])/4);
      c.lum[i] = Math.round((light + 2*c.lum[i] + d.lum[i])/4);
    });
  }

  // Penalize squared second differences while staying near the matched poses.
  // Share each weight across a paw so its points respond together. Keep both
  // endpoints fixed and leave low-acceleration intervals largely unchanged.
  function dampAcceleration(trial, ids, scale) {
    var n = trial.length, weight = new Float64Array(n);
    for (var k = 1; k < n-1; k++) {
      var sum = 0;
      for (var m = 0; m < ids.length; m++) {
        for (var j = 3*ids[m]; j < 3*ids[m]+3; j++) {
          var change = trial[k-1].xyz[j] - 2*trial[k].xyz[j] + trial[k+1].xyz[j];
          sum += change*change;
        }
      }
      var rms2 = sum * scale * scale / ids.length;
      weight[k] = 0.18 * rms2 / (rms2 + 0.04*0.04);
    }
    // Fixed-step descent on position error plus weighted acceleration.
    var x = new Float64Array(n), gradient = new Float64Array(n);
    ids.forEach(function (id) {
      for (var j = 3*id; j < 3*id+3; j++) {
        for (var k = 0; k < n; k++) x[k] = trial[k].xyz[j];
        for (var pass = 0; pass < 6; pass++) {
          for (var k = 0; k < n; k++) gradient[k] = x[k] - trial[k].xyz[j];
          for (var k = 1; k < n-1; k++) {
            var a = weight[k] * (x[k-1] - 2*x[k] + x[k+1]);
            gradient[k-1] += a;
            gradient[k] -= 2*a;
            gradient[k+1] += a;
          }
          for (var k = 1; k < n-1; k++) x[k] -= 0.25 * gradient[k];
        }
        for (var k = 1; k < n-1; k++) trial[k].xyz[j] = Math.round(x[k]);
      }
    });
  }

  function trackPaws(frames, scale) {
    var slots = [[], []];
    labels.forEach(function (g,i) { if (g === 1 || g === 2) slots[g-1].push(i); });
    for (var start = 0; start < frames.length; start = end) {
      var end = start+1;
      while (end < frames.length && frames[end].info.trial === frames[start].info.trial) end++;
      var trial = frames.slice(start, end);
      slots.forEach(function (ids) {
        var samples = trial.map(function (f) { return ids.filter(function (i) { return f.lum[i] >= 16; }); });
        var count = Math.max.apply(null, samples.map(function (s) { return s.length; }));
        var active = ids.slice(0, count);
        trial.forEach(function (f,k) {
          var prev = trial[k-1], points = samples[k];
          if (!points.length && !prev) return;
          var dst = { xyz: f.xyz, lum: f.lum, raw: f.xyz.slice(), light: f.lum.slice() };
          ids.forEach(function (i) { f.lum[i] = 0; });
          // Two trials lack the final right-paw observation.
          if (!points.length) {
            active.forEach(function (i) {
              f.xyz.set(prev.xyz.subarray(3*i, 3*i+3), 3*i);
              f.lum[i] = prev.lum[i];
            });
            return;
          }
          var expanded = active.map(function (_,i) { return points[Math.floor(i*points.length/count)]; });
          matchRegions(prev || f, dst, active.slice(), expanded);
          if (prev) refineMatches(prev, f, active);
        });
        if (count) smoothTracks(trial, active, samples);
        if (count && ids === slots[1]) {
          stabilizeRightPaw(trial, active);
          if (!samples[samples.length-1].length) easeMissingEnd(trial, active);
        }
        if (count) dampAcceleration(trial, active, scale);
      });
    }
    return slots[0].concat(slots[1]);
  }

  // Uniform cubic B-spline weights keep position, velocity and acceleration
  // continuous across frame boundaries. Repeat endpoints within each trial
  // so the final bin eases into the last observation without borrowing data.
  function blendPaws(k, next, t) {
    var frames = view.data.frames, a = frames[k], b = frames[next];
    var prev = frames[k-1], after = frames[next+1];
    if (!prev || prev.info.trial !== a.info.trial) prev = a;
    if (!after || after.info.trial !== b.info.trial) after = b;
    var u = 1-t, wp = u*u*u / 6, wn = t*t*t / 6;
    var wa = (4 - 6*t*t + 3*t*t*t) / 6, wb = 1 - wp - wa - wn;
    var scale = view.data.meta.scale;
    for (var m = 0; m < pawSlots.length; m++) {
      var i = pawSlots[m];
      if (a.lum[i] < 16 || b.lum[i] < 16) continue;
      var p = prev.lum[i] >= 16 ? prev : a, q = after.lum[i] >= 16 ? after : b;
      view.fade[i] = 1;
      view.lum[i] = Math.round(wp*p.lum[i] + wa*a.lum[i] + wb*b.lum[i] + wn*q.lum[i]);
      for (var j = 3*i; j < 3*i+3; j++) {
        view.cur[j] = (wp*p.xyz[j] + wa*a.xyz[j] + wb*b.xyz[j] + wn*q.xyz[j]) * scale;
      }
    }
  }

  function start() {
    Promise.all([json('static/data/body_tuning.json?v=3'), json('static/data/teaser_video.json?v=16').then(Cloud.loadSession), json('static/data/enc-mouth.json?v=9').then(Cloud.loadSession)]).then(function (res) {
      data = res[0]; clip = res[1]; mouth = res[2];
      if (mouth.frames.length !== clip.frames.length || mouth.frames.some(function (f, i) {
        var ref = clip.frames[i].info;
        return f.info.trial !== ref.trial || f.info.bin !== ref.bin;
      })) throw new Error('Mouth frames do not match the encoding trials');
      ['recorded', 'predicted', 'movement'].forEach(function (k) { data[k] = b64(data[k]); });
      labels = b64(data.cloud_labels);
      if (labels.length !== clip.meta.rig_start) throw new Error('Body part labels do not match the cloud');
      var source = refinePaws(clip);
      pawSlots = trackPaws(source.frames, source.meta.scale);
      pawClip = turnWheel(source);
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
          if (view.data === mouth) paintFace();
        }
      };
      view.setSession(pawClip, 0);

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
