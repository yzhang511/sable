/* Animated SABLE logo: a cute sable rendered as a sparse two-tone 3D point cloud, watched by two
 * cameras in front of it. Behind the sable hang the two 2D images those cameras see, each drawn
 * as the cloud projected through that camera.
 *
 * The sable is one smooth implicit surface (a soft union of ellipsoids: round head, short muzzle,
 * small round ears, upright body, paws held at the chest, bushy curled tail). Candidate points
 * are projected onto that surface and thinned to an even spacing, so the dots read as a clean
 * scan rather than overlapping blobs. Eyes and nose are small dense dot patches on the face.
 */
(function () {
  'use strict';
  var canvas = document.querySelector('canvas.hero-mark');
  if (!canvas) return;
  var ctx = canvas.getContext('2d');
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  // deterministic random numbers so the cloud looks the same on every load
  var seed = 11;
  function rand() { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; }

  // two tones only: white fur and purple fur (plus a deeper purple for eyes, nose and paws)
  var WHITE = [246, 243, 255], LAV = [158, 130, 255], DEEP = [112, 80, 232];

  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function rotX(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c]; }
  function rotZ(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]; }

  // primitives: center c, radii r, optional tilt rx / rz, blend radius k, group g
  var prims = [
    { g: 'head', c: [0, 0.58, 0.02], r: [0.38, 0.32, 0.33], k: 0 },
    { g: 'head', c: [0, 0.47, 0.27], r: [0.16, 0.12, 0.17], k: 0.12 },          // muzzle
    { g: 'head', c: [-0.19, 0.46, 0.14], r: [0.19, 0.15, 0.17], k: 0.08 },       // cheek fluff
    { g: 'head', c: [0.19, 0.46, 0.14], r: [0.19, 0.15, 0.17], k: 0.08 },
    { g: 'head', c: [-0.29, 0.86, -0.04], r: [0.12, 0.11, 0.06], rz: 0.4, k: 0.04 },  // ears
    { g: 'head', c: [0.29, 0.86, -0.04], r: [0.12, 0.11, 0.06], rz: -0.4, k: 0.04 },
    { g: 'body', c: [0, 0.22, -0.04], r: [0.24, 0.2, 0.22], k: 0.12 },            // neck
    { g: 'body', c: [0, -0.1, -0.06], r: [0.34, 0.34, 0.32], k: 0.14 },          // chest
    { g: 'body', c: [0, -0.42, -0.04], r: [0.41, 0.27, 0.36], k: 0.14 },        // haunches
    { g: 'arm', c: [-0.13, -0.01, 0.24], r: [0.08, 0.15, 0.085], rx: -0.6, k: 0.05 },
    { g: 'arm', c: [0.13, -0.01, 0.24], r: [0.08, 0.15, 0.085], rx: -0.6, k: 0.05 },
    { g: 'paw', c: [-0.11, 0.1, 0.38], r: [0.1, 0.075, 0.085], k: 0.03 },
    { g: 'paw', c: [0.11, 0.1, 0.38], r: [0.1, 0.075, 0.085], k: 0.03 },
    { g: 'foot', c: [-0.2, -0.66, 0.26], r: [0.1, 0.06, 0.15], k: 0.05 },
    { g: 'foot', c: [0.2, -0.66, 0.26], r: [0.1, 0.06, 0.15], k: 0.05 }
  ];
  // bushy tail curling from behind around the right side to the front
  for (var ti = 0; ti <= 6; ti++) {
    var a = -2.2 + ti * 0.5, rad = 0.12 + 0.035 * Math.sin(ti / 6 * Math.PI);
    prims.push({ g: 'tail', c: [0.5 * Math.cos(a) + 0.04, -0.6 + 0.025 * ti, 0.42 * Math.sin(a) + 0.02], r: [rad, rad * 0.9, rad], k: 0.06 });
  }

  function ellip(pr, p) {
    var d = sub(p, pr.c);
    if (pr.rz) d = rotZ(d, -pr.rz);
    if (pr.rx) d = rotX(d, -pr.rx);
    var q0 = Math.hypot(d[0] / pr.r[0], d[1] / pr.r[1], d[2] / pr.r[2]);
    var q1 = Math.hypot(d[0] / (pr.r[0] * pr.r[0]), d[1] / (pr.r[1] * pr.r[1]), d[2] / (pr.r[2] * pr.r[2]));
    return q0 * (q0 - 1) / (q1 || 1e-6);
  }
  function smin(a, b, k) { if (k <= 0) return Math.min(a, b); var h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * 0.25; }
  function field(p) {
    var f = 1e9, best = 0, bd = 1e9;
    for (var i = 0; i < prims.length; i++) {
      var d = ellip(prims[i], p);
      f = i ? smin(f, d, prims[i].k) : d;
      if (d < bd) { bd = d; best = i; }
    }
    return [f, best];
  }
  function grad(p) {
    var e = 0.003;
    return norm([field([p[0] + e, p[1], p[2]])[0] - field([p[0] - e, p[1], p[2]])[0],
                 field([p[0], p[1] + e, p[2]])[0] - field([p[0], p[1] - e, p[2]])[0],
                 field([p[0], p[1], p[2] + e])[0] - field([p[0], p[1], p[2] - e])[0]]);
  }

  // fur tone by position on the body
  function tone(p, g) {
    if (g === 'paw') return WHITE;
    if (g === 'foot') return DEEP;
    if (g === 'tail') return LAV;
    if (g === 'head') {
      var ear = p[1] > 0.8;
      if (ear) return p[2] > -0.02 && Math.abs(p[0]) < 0.31 ? LAV : WHITE;  // pale rims
      return p[2] > 0.12 && p[1] < 0.7 ? WHITE : LAV;  // pale face, cheeks and muzzle
    }
    if (g === 'body') return p[2] > 0.08 && Math.abs(p[0]) < 0.17 && p[1] > -0.05 ? WHITE : LAV;  // throat bib
    return LAV;
  }

  // candidates: sample each primitive's surface, project onto the blended surface
  var cand = [];
  prims.forEach(function (pr) {
    var n = Math.round(900 * (pr.r[0] * pr.r[1] + pr.r[1] * pr.r[2] + pr.r[0] * pr.r[2]) * 4) + 20;
    for (var i = 0; i < n; i++) {
      var u = rand() * 2 - 1, th = rand() * 6.2832, s = Math.sqrt(1 - u * u);
      var d = [Math.cos(th) * s * pr.r[0], u * pr.r[1], Math.sin(th) * s * pr.r[2]];
      if (pr.rx) d = rotX(d, pr.rx);
      if (pr.rz) d = rotZ(d, pr.rz);
      var p = [pr.c[0] + d[0], pr.c[1] + d[1], pr.c[2] + d[2]];
      for (var it = 0; it < 6; it++) {
        var fv = field(p)[0], gv = grad(p);
        p = [p[0] - gv[0] * fv, p[1] - gv[1] * fv, p[2] - gv[2] * fv];
      }
      if (Math.abs(field(p)[0]) < 0.004) cand.push(p);
    }
  });
  // even spacing: greedy thinning on a hash grid
  var SPACING = 0.036, cell = {}, pts = [];
  function key(p) { return Math.floor(p[0] / SPACING) + ',' + Math.floor(p[1] / SPACING) + ',' + Math.floor(p[2] / SPACING); }
  cand.forEach(function (p) {
    var gx = Math.floor(p[0] / SPACING), gy = Math.floor(p[1] / SPACING), gz = Math.floor(p[2] / SPACING);
    for (var x = -1; x <= 1; x++) for (var y = -1; y <= 1; y++) for (var z = -1; z <= 1; z++) {
      var list = cell[(gx + x) + ',' + (gy + y) + ',' + (gz + z)];
      if (list) for (var m = 0; m < list.length; m++) {
        var o = list[m];
        if ((o[0] - p[0]) * (o[0] - p[0]) + (o[1] - p[1]) * (o[1] - p[1]) + (o[2] - p[2]) * (o[2] - p[2]) < SPACING * SPACING) return;
      }
    }
    (cell[key(p)] = cell[key(p)] || []).push(p);
    var g = prims[field(p)[1]].g;
    pts.push({ p: p, n: grad(p), col: tone(p, g), tag: g === 'head' ? 'head' : g, small: false });
  });

  // eyes and nose: dense dot patches laid on the face, found by marching rays from the front
  function onFace(x, y) {
    var p = [x, y, 1];
    for (var i = 0; i < 80; i++) { var fv = field(p)[0]; if (fv < 0.001) break; p[2] -= Math.max(fv, 0.004); }
    return p;
  }
  function patch(cx, cy, rx, ry, n, col, tag) {
    var c = onFace(cx, cy), nrm = grad(c);
    var right = norm(cross([0, 1, 0], nrm)), up = cross(nrm, right);
    for (var i = 0; i < n; i++) {
      var rr = Math.sqrt((i + 0.5) / n), th = i * 2.399963;
      var u = Math.cos(th) * rr * rx, v = Math.sin(th) * rr * ry;
      var p = [c[0] + right[0] * u + up[0] * v + nrm[0] * 0.012, c[1] + right[1] * u + up[1] * v + nrm[1] * 0.012,
               c[2] + right[2] * u + up[2] * v + nrm[2] * 0.012];
      pts.push({ p: p, n: nrm, col: col, tag: tag, small: true, cy: c[1] });
    }
    return [c, nrm];
  }
  [-0.14, 0.14].forEach(function (ex) {
    var e = patch(ex, 0.6, 0.05, 0.056, 32, DEEP, 'eye');
    pts.push({ p: [e[0][0] - 0.012 + e[1][0] * 0.05, e[0][1] + 0.018, e[0][2] + e[1][2] * 0.05], n: e[1], col: [255, 255, 255], tag: 'eye', small: true, glint: true, cy: e[0][1] });
  });
  patch(0, 0.5, 0.048, 0.032, 18, DEEP, 'nose');

  // posed point: blinking eyes, a gentle head tilt, and breathing
  var tilt = 0, breath = 0, LIGHT = norm([-0.4, 0.6, 0.7]);
  function pose(q, blink) {
    var p = q.p;
    if (q.tag === 'eye' && !q.glint) p = [p[0], q.cy + (p[1] - q.cy) * blink, p[2]];
    if (q.tag === 'head' || q.tag === 'eye' || q.tag === 'nose') {
      var d = rotZ([p[0], p[1] - 0.3, p[2]], tilt);
      return [d[0], d[1] + 0.3, d[2]];
    }
    if (q.tag === 'body') return [p[0] * (1 + breath), p[1], p[2] * (1 + breath)];
    return p;
  }

  // two cameras spread wide in front of the sable, both aimed at it; each has an image panel
  // hanging behind the sable on its own side
  var target = [0, 0.15, 0];
  var cams = [
    { pos: [-1.2, 0.05, 1.25], col: '185,166,255', panel: [-1.2, 0.5, -1.3] },
    { pos: [1.2, 0.05, 1.25], col: '244,241,255', panel: [1.2, 0.5, -1.3] }
  ];
  var PHW = 0.5, PHH = 0.42;  // panel half width / height
  cams.forEach(function (cam) {
    var f = norm(sub(target, cam.pos));
    var right = norm(cross(f, [0, 1, 0])), up = cross(right, f);
    cam.f = f; cam.right = right; cam.up = up;
    var dist = 0.28, hw = 0.15, hh = 0.12;
    cam.corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(function (s) {
      return [cam.pos[0] + f[0] * dist + right[0] * hw * s[0] + up[0] * hh * s[1],
              cam.pos[1] + f[1] * dist + right[1] * hw * s[0] + up[1] * hh * s[1],
              cam.pos[2] + f[2] * dist + right[2] * hw * s[0] + up[2] * hh * s[1]];
    });
    // fit the rest-pose image into the panel once, so the projection stays steady
    var lo = [1e9, 1e9], hi = [-1e9, -1e9];
    pts.forEach(function (q) {
      var uv = camUV(cam, q.p);
      lo = [Math.min(lo[0], uv[0]), Math.min(lo[1], uv[1])];
      hi = [Math.max(hi[0], uv[0]), Math.max(hi[1], uv[1])];
    });
    cam.mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
    cam.scale = 0.84 * Math.min(2 * PHW / (hi[0] - lo[0]), 2 * PHH / (hi[1] - lo[1]));
  });
  function camUV(cam, p) {
    var v = sub(p, cam.pos), z = dot(v, cam.f);
    return [dot(v, cam.right) / z, dot(v, cam.up) / z];
  }
  // where a point lands on a camera's image panel, in world space
  function onPanel(cam, p) {
    var uv = camUV(cam, p);
    return [cam.panel[0] + (uv[0] - cam.mid[0]) * cam.scale, cam.panel[1] + (uv[1] - cam.mid[1]) * cam.scale, cam.panel[2]];
  }

  var t0 = performance.now(), visible = true, raf = 0;

  function draw(now) {
    raf = 0;
    var t = reduced.matches ? 1.2 : (now - t0) / 1000;
    var dpr = Math.min(window.devicePixelRatio || 1, 2), cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (!cw) return;
    if (canvas.width !== Math.round(cw * dpr)) { canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr); }
    var w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    var yaw = 0.18 * Math.sin(t * 0.45), pitch = 0.16;
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    var D = 6.2, f = h * 2.4, ox = w / 2, oy = h * 0.52;
    var blink = (t % 4.2) > 4.02 ? 0.15 : 1;
    tilt = reduced.matches ? 0.08 : 0.1 * Math.sin(t * 0.8);  // curious head tilt
    breath = 0.012 * Math.sin(t * 2.4);
    var unit = h / (150 * dpr);
    function proj(p) {
      var x1 = p[0] * cy + p[2] * sy, z1 = -p[0] * sy + p[2] * cy;
      var y2 = p[1] * cp - z1 * sp, z2 = p[1] * sp + z1 * cp, d = D - z2;
      return [ox + f * x1 / d, oy - f * y2 / d, d];
    }
    function poly(cs) { ctx.beginPath(); cs.forEach(function (c, m) { if (m) ctx.lineTo(c[0], c[1]); else ctx.moveTo(c[0], c[1]); }); ctx.closePath(); }
    var active = Math.floor(t / 1.6) % 2;

    // image panels behind the sable
    cams.forEach(function (cam, k) {
      var on = reduced.matches || k === active;
      var pc = cam.panel;
      var cs = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(function (s) { return proj([pc[0] + PHW * s[0], pc[1] + PHH * s[1], pc[2]]); });
      poly(cs);
      ctx.fillStyle = 'rgba(' + cam.col + ',' + (on ? 0.07 : 0.035) + ')'; ctx.fill();
      ctx.lineWidth = 1 * dpr; ctx.strokeStyle = 'rgba(' + cam.col + ',' + (on ? 0.8 : 0.35) + ')'; ctx.stroke();
    });

    var buf = [];
    for (var i = 0; i < pts.length; i++) {
      var q = pts[i], p = pose(q, blink), pr = proj(p);
      // back-face test against the viewer: points on the far side are drawn faint
      var nz = -q.n[0] * sy * cp + q.n[1] * sp + q.n[2] * cy * cp;
      var sh = q.small ? 1 : 0.72 + 0.28 * Math.max(0, dot(q.n, LIGHT));
      buf.push([pr[2], pr[0], pr[1], [q.col[0] * sh, q.col[1] * sh, q.col[2] * sh], q.small || nz > -0.05 ? 0.95 : 0.1, q.small ? 0.85 : 0.72]);
      // the same point as seen by each camera, if it faces that camera
      for (var k = 0; k < 2; k++) {
        var cam = cams[k];
        if (!q.small && dot(q.n, sub(cam.pos, q.p)) < 0) continue;
        if (q.glint) continue;
        var pp = proj(onPanel(cam, p));
        buf.push([pp[2], pp[0], pp[1], q.col, k === active || reduced.matches ? 0.75 : 0.4, 0.55]);
      }
    }
    buf.sort(function (a, b) { return b[0] - a[0]; });
    for (var j = 0; j < buf.length; j++) {
      var e = buf[j], c = e[3];
      ctx.fillStyle = 'rgba(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ',' + e[4] + ')';
      ctx.beginPath(); ctx.arc(e[1], e[2], e[5] * dpr * unit * (D / e[0]), 0, 6.283); ctx.fill();
    }

    // cameras: frustum wireframes, the active one brighter with a dashed sightline to its panel
    ctx.lineWidth = 1.2 * dpr;
    cams.forEach(function (cam, k) {
      var on = reduced.matches || k === active;
      var a = proj(cam.pos), cs = cam.corners.map(proj), tg = proj(target);
      ctx.strokeStyle = 'rgba(' + cam.col + ',' + (on ? 0.95 : 0.45) + ')';
      ctx.fillStyle = 'rgba(' + cam.col + ',' + (on ? 0.2 : 0.07) + ')';
      poly(cs); ctx.fill(); ctx.stroke();
      ctx.beginPath(); cs.forEach(function (c) { ctx.moveTo(a[0], a[1]); ctx.lineTo(c[0], c[1]); }); ctx.stroke();
      ctx.fillStyle = 'rgba(' + cam.col + ',1)';
      ctx.beginPath(); ctx.arc(a[0], a[1], 2.2 * dpr, 0, 6.283); ctx.fill();
      if (on) {
        ctx.save(); ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.lineDashOffset = -t * 12 * dpr;
        ctx.strokeStyle = 'rgba(' + cam.col + ',0.55)'; ctx.lineWidth = 0.9 * dpr;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(tg[0], tg[1]); ctx.stroke(); ctx.restore();
      }
    });
    if (!reduced.matches && visible) raf = requestAnimationFrame(draw);
  }
  function kick() { if (!raf) raf = requestAnimationFrame(draw); }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) kick(); }).observe(canvas);
  }
  if ('ResizeObserver' in window) new ResizeObserver(kick).observe(canvas);
  reduced.addEventListener && reduced.addEventListener('change', kick);
  kick();
})();
