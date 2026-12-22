/* SABLE point-cloud viewer.
 *
 * Loads the real SABLE zero-shot reconstructions written by tools/build_assets.py
 * (static/data/clouds.json + one .bin per held-out IBL session) and draws them with a small
 * z-buffered splat renderer on a 2D canvas. Every frame of a session shares the same
 * pixel subset (SABLE predicts one Gaussian per pixel), so switching frames tweens each
 * point from its old to its new 3D position.
 *
 * Exposes window.SableCloud = { load, loadSession, View }.
 */
(function () {
  'use strict';

  var MANIFEST_URL = 'static/data/clouds.json?v=1';
  var MIN_LUM = 16;
  var GRID_STEP = 0.0125;  // world spacing of neighbouring grid points (normalized cloud ~2 wide)
  var TINT = [[185, 166, 255], [246, 168, 98]];  // left camera (lavender), right camera (amber)
  var manifestPromise = null;
  var sessionCache = {};

  function load() {
    if (!manifestPromise) {
      manifestPromise = fetch(MANIFEST_URL).then(function (r) {
        if (!r.ok) throw new Error('clouds.json ' + r.status);
        return r.json();
      });
    }
    return manifestPromise;
  }

  function loadSession(meta) {
    if (!sessionCache[meta.session]) {
      sessionCache[meta.session] = fetch(meta.file + '?v=' + (meta.version || 1)).then(function (r) {
        if (!r.ok) throw new Error(meta.file + ' ' + r.status);
        return r.arrayBuffer();
      }).then(function (buf) {
        var n = meta.n_points;
        return {
          meta: meta,
          n: n,
          viewId: new Uint8Array(buf, 0, n),
          frames: meta.frames.map(function (f) {
            return {
              xyz: new Int16Array(buf, f.xyz_offset, n * 3),
              lum: new Uint8Array(buf, f.lum_offset, n),
              cams: f.cams,
              info: f
            };
          })
        };
      });
    }
    return sessionCache[meta.session];
  }

  var reduced = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };

  /* View: one canvas that shows one session at a time. */
  function View(canvas, opts) {
    opts = opts || {};
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.colorMode = opts.colorMode || 'appearance';
    this.showCams = !!opts.showCams;
    this.spin = !!opts.spin;
    this.zoom = opts.zoom || 1;
    this.baseYaw = opts.yaw != null ? opts.yaw : 0.35;
    this.basePitch = opts.pitch != null ? opts.pitch : 0.12;
    this.yaw = this.baseYaw;
    this.pitch = this.basePitch;
    this.onFrame = opts.onFrame || null;
    // viewMix: when set (0..1), show view-1 points with that probability and view-0 points with
    // the rest, as a stable per-point dither, to cross-fade between the two cameras' surfaces
    this.viewMix = opts.viewMix != null ? opts.viewMix : null;
    // soft: gentler tone curve, depth fog and eye-dome lighting (edge shading from the depth
    // buffer), which makes the shape of a point cloud far easier to read
    this.soft = !!opts.soft;
    this.discrete = !!opts.discrete;
    this.data = null;
    this.frameIdx = 0;
    this.tween = 1;
    this.tweenStart = 0;
    this.from = null;
    this.cur = null;
    this.lum = null;
    this.dirty = true;
    this.visible = true;
    this.dragging = false;
    this.userTouched = false;
    this.t0 = performance.now();
    this.img = null;
    this.zbuf = null;
    var self = this;
    if (opts.interactive !== false) this._bindDrag();
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        self.visible = es[0].isIntersecting;
        if (self.visible) { self.dirty = true; self._kick(); }
      }).observe(canvas);
    }
    if ('ResizeObserver' in window) new ResizeObserver(function () { self.dirty = true; self._kick(); }).observe(canvas);
    this._raf = 0;
  }

  View.prototype.setSession = function (data, frameIdx) {
    this.data = data;
    this.frameIdx = frameIdx || 0;
    this.cur = new Float32Array(data.n * 3);
    this.from = new Float32Array(data.n * 3);
    this._copyFrame(this.cur, this.frameIdx);
    this.lum = data.frames[this.frameIdx].lum;
    this.tween = 1;
    this.dirty = true;
    this._kick();
  };

  View.prototype._copyFrame = function (dst, idx) {
    var src = this.data.frames[idx].xyz, s = this.data.meta.scale;
    for (var i = 0; i < src.length; i++) dst[i] = src[i] * s;
  };

  View.prototype.setFrame = function (idx, animate) {
    if (!this.data || idx === this.frameIdx) return;
    this.from.set(this.cur);
    this.frameIdx = idx;
    this.lum = this.data.frames[idx].lum;
    if (animate === false || reduced.matches) {
      this._copyFrame(this.cur, idx);
      this.tween = 1;
    } else {
      this.tween = 0;
      this.tweenStart = performance.now();
    }
    this.dirty = true;
    this._kick();
  };

  /* setBlend: show a continuous mix of frames a and b (u in [0, 1]), for clock-driven playback. */
  View.prototype.setBlend = function (a, b, u) {
    if (!this.data) return;
    var fa = this.data.frames[a].xyz, fb = this.data.frames[b].xyz, s = this.data.meta.scale, cur = this.cur;

    this.frameIdx = u < 0.5 ? a : b;
    var la = this.data.frames[a].lum, lb = this.data.frames[b].lum;
    if (!this.blendedLum || this.blendedLum.length !== la.length) this.blendedLum = new Uint8Array(la.length);
    var maxStep = 0.15 / s;
    for (var j = 0; j < la.length; j++) {
      var i = 3 * j, dx = fb[i] - fa[i], dy = fb[i + 1] - fa[i + 1], dz = fb[i + 2] - fa[i + 2];
      var t = u;
      // A pixel that jumps between surfaces has no reliable path. Switch
      // samples at staggered times instead of drawing points through empty space.
      if (la[j] < MIN_LUM || lb[j] < MIN_LUM || dx * dx + dy * dy + dz * dz > maxStep * maxStep) {
        t = u > (Math.imul(j + 1, 2654435761) >>> 0) / 4294967296 ? 1 : 0;
      }
      cur[i] = (fa[i] + dx * t) * s;
      cur[i + 1] = (fa[i + 1] + dy * t) * s;
      cur[i + 2] = (fa[i + 2] + dz * t) * s;
      this.blendedLum[j] = Math.round(la[j] + t * (lb[j] - la[j]));
    }
    this.lum = this.blendedLum;
    this.tween = 1;
    this.dirty = true;
    this._kick();
  };

  View.prototype.set = function (key, value) { this[key] = value; this.dirty = true; this._kick(); };

  View.prototype.resetView = function () {
    this.yaw = this.baseYaw; this.pitch = this.basePitch; this.userTouched = false; this.t0 = performance.now();
    this.dirty = true; this._kick();
  };

  View.prototype._bindDrag = function () {
    var self = this, c = this.canvas, drag = null;
    c.style.touchAction = 'none';
    c.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) return;
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw: self.yaw, pitch: self.pitch };
      self.dragging = true; self.userTouched = true;
      c.setPointerCapture(e.pointerId);
      c.classList.add('is-grabbing');
    });
    c.addEventListener('pointermove', function (e) {
      if (!drag || e.pointerId !== drag.id) return;
      self.yaw = drag.yaw + (e.clientX - drag.x) * 0.009;
      self.pitch = Math.max(-1.2, Math.min(1.2, drag.pitch + (e.clientY - drag.y) * 0.007));
      self.dirty = true; self._kick();
    });
    var end = function () { drag = null; self.dragging = false; c.classList.remove('is-grabbing'); };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('dblclick', function () { self.resetView(); });
    c.addEventListener('keydown', function (e) {
      var step = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
      if (!step) return;
      e.preventDefault();
      self.userTouched = true;
      self.yaw += step[0];
      self.pitch = Math.max(-1.2, Math.min(1.2, self.pitch + step[1]));
      self.dirty = true; self._kick();
    });
  };

  View.prototype._kick = function () {
    if (this._raf) return;
    var self = this;
    this._raf = requestAnimationFrame(function (now) { self._raf = 0; self._tick(now); });
  };

  View.prototype._tick = function (now) {
    if (!this.visible || !this.data) return;
    var animating = false;
    if (this.tween < 1) {
      var t = Math.min(1, (now - this.tweenStart) / 520);
      var e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      var src = this.data.frames[this.frameIdx].xyz, s = this.data.meta.scale, from = this.from, cur = this.cur;
      for (var i = 0; i < cur.length; i++) cur[i] = from[i] + (src[i] * s - from[i]) * e;
      this.tween = t;
      animating = true;
    }
    if (this.spin && !this.dragging && !this.userTouched && !reduced.matches) {
      var el = (now - this.t0) / 1000;
      this.yaw = this.baseYaw + 0.55 * Math.sin(el * 0.35);
      this.pitch = this.basePitch + 0.08 * Math.sin(el * 0.23);
      animating = true;
    }
    if (this.onFrame) animating = this.onFrame(now) || animating;
    if (animating || this.dirty) { this.render(); this.dirty = false; }
    if (animating) this._kick();
  };

  View.prototype.render = function () {
    var c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1, 2);
    var cw = c.clientWidth, ch = c.clientHeight;
    if (!cw || !ch) return;
    var w = Math.round(cw * dpr), h = Math.round(ch * dpr);
    if (c.width !== w || c.height !== h || !this.img) {
      c.width = w; c.height = h;
      this.img = this.ctx.createImageData(w, h);
      this.pix = new Uint32Array(this.img.data.buffer);
      this.zbuf = new Float32Array(w * h);
    }
    var pix = this.pix, zbuf = this.zbuf;
    pix.fill(0);
    zbuf.fill(1e9);
    var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    var D = this.discrete ? 5.4 : 3.4, f = Math.min(w, h) * 1.05 * this.zoom, ox = w / 2, oy = h / 2;
    var cur = this.cur, lum = this.lum, view = this.data.viewId, n = this.data.n;
    var byCam = this.colorMode === 'camera';
    // little-endian RGBA packed as ABGR
    var lut0 = new Uint32Array(256), lut1 = new Uint32Array(256);
    for (var v = 0; v < 256; v++) {
      var g = Math.min(255, Math.round(255 * Math.pow(v / 255, 0.8) * 1.12));
      if (byCam) {
        var k = 0.35 + 0.65 * v / 255;
        lut0[v] = (255 << 24) | (Math.round(TINT[0][2] * k) << 16) | (Math.round(TINT[0][1] * k) << 8) | Math.round(TINT[0][0] * k);
        lut1[v] = (255 << 24) | (Math.round(TINT[1][2] * k) << 16) | (Math.round(TINT[1][1] * k) << 8) | Math.round(TINT[1][0] * k);
      } else {
        lut0[v] = lut1[v] = (255 << 24) | (g << 16) | (g << 8) | g;
      }
    }
    var spacing = GRID_STEP * 1.25 * f, mix = this.viewMix, soft = this.soft && !byCam;
    if (soft) {
      for (v = 0; v < 256; v++) {
        var gs = Math.round(16 + 224 * Math.pow(v / 255, 0.95));
        lut0[v] = lut1[v] = (255 << 24) | (gs << 16) | (gs << 8) | gs;
      }
    }
    for (var i = 0; i < n; i++) {
      var l = lum[i];
      if (l < MIN_LUM) continue;
      if (mix !== null) {
        var hv = (Math.imul(i, 2654435761) >>> 0) / 4294967296;
        if (view[i] ? hv >= mix : hv >= 1 - mix) continue;
      }
      var x = cur[3 * i], y = cur[3 * i + 1], z = cur[3 * i + 2];
      var x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
      var y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
      var d = D - z2;
      if (d < 0.3) continue;
      var px = ox + f * x1 / d, py = oy - f * y2 / d;
      var s = this.discrete ? Math.max(1, Math.round(dpr)) : Math.max(1, Math.round(spacing / d));
      var x0 = Math.round(px - s / 2), y0 = Math.round(py - s / 2);
      if (x0 < 0 || y0 < 0 || x0 + s > w || y0 + s > h) continue;
      var col = view[i] ? lut1[l] : lut0[l];
      if (this.discrete) {
        // Use original luminance and depth to separate overlapping surfaces.
        var gray = Math.max(78, Math.min(255, Math.round(85 + 0.85 * l + 83 * z2)));
        col = (255 << 24) | gray * 0x010101;
      }
      for (var yy = 0; yy < s; yy++) {
        var row = (y0 + yy) * w + x0;
        for (var xx = 0; xx < s; xx++) {
          var p = row + xx;
          if (d < zbuf[p]) { zbuf[p] = d; pix[p] = col; }
        }
      }
    }
    if (soft) this._shade(w, h, dpr);
    this.ctx.putImageData(this.img, 0, 0);
    if (this.showCams) this._drawCams(cy, sy, cp, sp, D, f, ox, oy, dpr);
  };

  /* depth fog + eye-dome lighting over the rendered depth buffer */
  View.prototype._shade = function (w, h, dpr) {
    var pix = this.pix, zbuf = this.zbuf, n = w * h, dmin = 1e9, dmax = -1e9, p;
    for (p = 0; p < n; p++) { var z = zbuf[p]; if (z < 1e8) { if (z < dmin) dmin = z; if (z > dmax) dmax = z; } }
    if (dmax <= dmin) return;
    var r = Math.max(1, Math.round(1.5 * dpr)), offs = [-r, r, -r * w, r * w, -r * w - r, -r * w + r, r * w - r, r * w + r];
    var span = dmax - dmin, STRENGTH = 60, MIN_STEP = 0.004;
    for (var y = r; y < h - r; y++) {
      for (var x = r; x < w - r; x++) {
        p = y * w + x;
        var d = zbuf[p];
        if (d >= 1e8) continue;
        var ld = Math.log(d), acc = 0;
        for (var k = 0; k < 8; k++) {
          var dn = zbuf[p + offs[k]];
          // empty neighbors count as far away, so silhouettes get an outline too
          // small steps between neighboring splats of one surface are ignored
          acc += dn >= 1e8 ? 0.012 : Math.max(0, ld - Math.log(dn) - MIN_STEP);
        }
        var edl = Math.exp(-STRENGTH * acc / 8);
        var fog = 1 - 0.35 * (d - dmin) / span;
        var g = (pix[p] & 255) * edl * fog;
        g = g < 0 ? 0 : g > 255 ? 255 : g | 0;
        pix[p] = (255 << 24) | (g << 16) | (g << 8) | g;
      }
    }
  };

  View.prototype._drawCams = function (cy, sy, cp, sp, D, f, ox, oy, dpr) {
    var cams = this.data.frames[this.frameIdx].cams, ctx = this.ctx;
    var proj = function (q) {
      var x1 = q[0] * cy + q[2] * sy, z1 = -q[0] * sy + q[2] * cy;
      var y2 = q[1] * cp - z1 * sp, z2 = q[1] * sp + z1 * cp, d = D - z2;
      return [ox + f * x1 / d, oy - f * y2 / d];
    };
    ctx.save();
    ctx.lineWidth = 1.5 * dpr;
    ctx.font = (600 * 1) + ' ' + Math.round(11 * dpr) + 'px Inter, sans-serif';
    cams.forEach(function (cam, k) {
      // the exported frustums are tiny markers; scale them up around the apex so they read
      var apex = cam[0], pts = cam.slice(1).map(function (q) {
        return [apex[0] + (q[0] - apex[0]) * 3.2, apex[1] + (q[1] - apex[1]) * 3.2, apex[2] + (q[2] - apex[2]) * 3.2];
      });
      var a = proj(apex), ps = pts.map(proj);
      ctx.strokeStyle = 'rgb(' + TINT[k].join(',') + ')';
      ctx.beginPath();
      ps.forEach(function (p) { ctx.moveTo(a[0], a[1]); ctx.lineTo(p[0], p[1]); });
      // corner order in the export is arbitrary: walk them by angle around their centroid
      var mx = (ps[0][0] + ps[1][0] + ps[2][0] + ps[3][0]) / 4, my = (ps[0][1] + ps[1][1] + ps[2][1] + ps[3][1]) / 4;
      var ring = ps.slice().sort(function (p, q) { return Math.atan2(p[1] - my, p[0] - mx) - Math.atan2(q[1] - my, q[0] - mx); });
      ring.push(ring[0]);
      ring.forEach(function (p, m) { if (m) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]); });
      ctx.stroke();
      ctx.fillStyle = '#ececf1';
      ctx.fillText(k ? 'right cam' : 'left cam', a[0] + 6 * dpr, a[1] - 6 * dpr);
    });
    ctx.restore();
  };

  window.SableCloud = { load: load, loadSession: loadSession, View: View };
})();
