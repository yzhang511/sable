/* Animated SABLE logo: a cute sable rendered as a sparse two-tone 3D point cloud, watched by two
 * cameras in front of it. Behind the sable hang the two 2D images those cameras see, each drawn
 * as the cloud projected through that camera.
 *
 * The animal is built procedurally from ellipsoids (head, cheek fluff, snout, ears, body, legs),
 * each sampled as surface points with a tone (white fur or purple fur) and a normal; points hidden
 * inside another part are dropped. Each frame the cloud is rotated, depth-sorted and splatted.
 */
(function () {
  'use strict';
  var canvas = document.querySelector('canvas.hero-mark');
  if (!canvas) return;
  var ctx = canvas.getContext('2d');
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  // deterministic random numbers so the cloud looks the same on every load
  var seed = 7;
  function rand() { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; }

  // two tones only: white fur and purple fur (plus a deeper purple for eyes and nose)
  var WHITE = [244, 241, 255], LAV = [185, 166, 255], DEEP = [124, 98, 236];

  var parts = [
    { tag: 'body', c: [0, -0.08, -0.2], r: [0.42, 0.5, 0.56], col: function (p) {
      return p[2] > 0.1 && Math.abs(p[0]) < 0.22 && p[1] > -0.3 ? WHITE : LAV;
    } },
    { tag: 'hip', c: [0, -0.32, -0.62], r: [0.38, 0.36, 0.32], col: function () { return LAV; } },
    { tag: 'head', c: [0, 0.55, 0.12], r: [0.4, 0.35, 0.36], col: function (p) {
      return Math.abs(p[0]) > 0.3 || p[2] < -0.05 ? LAV : WHITE;
    } },
    { tag: 'cheek', c: [-0.25, 0.43, 0.14], r: [0.25, 0.22, 0.26], col: function () { return WHITE; } },
    { tag: 'cheek', c: [0.25, 0.43, 0.14], r: [0.25, 0.22, 0.26], col: function () { return WHITE; } },
    { tag: 'snout', c: [0, 0.42, 0.45], r: [0.15, 0.115, 0.19], col: function () { return WHITE; } },
    { tag: 'ear', c: [-0.29, 0.9, 0.02], r: [0.13, 0.2, 0.05], rz: 0.3, taper: 0.55, col: earCol },
    { tag: 'ear', c: [0.29, 0.9, 0.02], r: [0.13, 0.2, 0.05], rz: -0.3, taper: 0.55, col: earCol },
    { tag: 'legL', c: [-0.2, -0.32, 0.3], r: [0.12, 0.26, 0.13], rx: -0.9, col: legCol },
    { tag: 'legR', c: [0.2, -0.62, 0.14], r: [0.12, 0.28, 0.13], col: legCol },
    { tag: 'pawL', c: [-0.21, -0.2, 0.52], r: [0.13, 0.09, 0.12], col: legCol },
    { tag: 'pawR', c: [0.2, -0.9, 0.24], r: [0.13, 0.07, 0.14], col: legCol },
    { tag: 'hindL', c: [-0.32, -0.66, -0.56], r: [0.13, 0.22, 0.15], col: legCol },
    { tag: 'hindR', c: [0.32, -0.66, -0.56], r: [0.13, 0.22, 0.15], col: legCol },
    { tag: 'eye', c: [-0.165, 0.6, 0.45], r: [0.058, 0.064, 0.036], n: 46, col: function () { return DEEP; } },
    { tag: 'eye', c: [0.165, 0.6, 0.45], r: [0.058, 0.064, 0.036], n: 46, col: function () { return DEEP; } },
    { tag: 'nose', c: [0, 0.462, 0.625], r: [0.05, 0.036, 0.034], n: 34, col: function () { return DEEP; } }
  ];
  function earCol(p, local) { return local[2] > 0.2 && Math.abs(local[0]) < 0.6 && local[1] < 0.75 ? LAV : WHITE; }
  function legCol() { return DEEP; }

  function rotZ(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]; }
  function rotX(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function inside(part, p, slack) {
    var d = sub(p, part.c);
    if (part.rz) d = rotZ(d, -part.rz);
    if (part.rx) d = rotX(d, -part.rx);
    var q = (d[0] / part.r[0]) * (d[0] / part.r[0]) + (d[1] / part.r[1]) * (d[1] / part.r[1]) + (d[2] / part.r[2]) * (d[2] / part.r[2]);
    return q < slack;
  }

  // sparse surface sampling; drop points buried inside another part
  var pts = [];
  var DENSITY = 260;  // points per unit^2 of surface
  function area(r) { var a = r[0], b = r[1], c = r[2], k = 1.6075; return 4 * Math.PI * Math.pow((Math.pow(a * b, k) + Math.pow(a * c, k) + Math.pow(b * c, k)) / 3, 1 / k); }
  parts.forEach(function (part, pi) {
    var small = part.tag === 'eye' || part.tag === 'nose';
    var count = small ? part.n : Math.round(area(part.r) * DENSITY * (part.taper ? 1.4 : 1));
    for (var i = 0; i < count; i++) {
      var y = 1 - 2 * (i + 0.5) / count, ring = Math.sqrt(1 - y * y), th = i * 2.399963 + rand() * 0.5;
      var fluff = small ? 1 : 1 + (rand() - 0.5) * 0.1;
      var local = [Math.cos(th) * ring, y, Math.sin(th) * ring];
      if (part.taper && y > 0) { local[0] *= 1 - part.taper * y; local[2] *= 1 - part.taper * 0.5 * y; }
      var d = [local[0] * part.r[0] * fluff, local[1] * part.r[1] * fluff, local[2] * part.r[2] * fluff];
      var nrm = [local[0] / part.r[0], local[1] / part.r[1], local[2] / part.r[2]];
      if (part.rx) { d = rotX(d, part.rx); nrm = rotX(nrm, part.rx); }
      if (part.rz) { d = rotZ(d, part.rz); nrm = rotZ(nrm, part.rz); }
      var p = [part.c[0] + d[0], part.c[1] + d[1], part.c[2] + d[2]];
      var buried = false;
      if (!small) {
        for (var k = 0; k < parts.length && !buried; k++) {
          if (k !== pi && parts[k].tag !== 'eye' && parts[k].tag !== 'nose' && inside(parts[k], p, 0.9)) buried = true;
        }
      }
      if (buried) continue;
      pts.push({ p: p, n: norm(nrm), col: part.col(p, local), tag: part.tag, small: small });
    }
  });
  // eye highlights
  [[-0.145, 0.63, 0.5], [0.185, 0.63, 0.5]].forEach(function (p) {
    pts.push({ p: p, n: [0, 0, 1], col: [255, 255, 255], tag: 'eye', small: true, glint: true });
  });

  // posed point (blinking eyes, bobbing raised paw)
  function pose(q, blink, lift) {
    var p = q.p;
    if (q.tag === 'eye' && !q.glint) return [p[0], 0.6 + (p[1] - 0.6) * blink, p[2]];
    if (q.tag === 'legL' || q.tag === 'pawL') return [p[0], p[1] + lift, p[2] + lift * 0.5];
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
    var D = 6.2, f = h * 1.95, ox = w / 2, oy = h * 0.47;
    var blink = (t % 4.2) > 4.02 ? 0.15 : 1;
    var lift = 0.06 * Math.sin(t * 2.2);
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
      var q = pts[i], p = pose(q, blink, lift), pr = proj(p);
      // back-face test against the viewer: points on the far side are drawn faint
      var nz = -q.n[0] * sy * cp + q.n[1] * sp + q.n[2] * cy * cp;
      buf.push([pr[2], pr[0], pr[1], q.col, q.small || nz > -0.1 ? 0.95 : 0.28, q.small ? 1.05 : 0.8]);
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
      ctx.fillStyle = 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + e[4] + ')';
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
