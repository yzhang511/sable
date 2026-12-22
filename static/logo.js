/* Animated SABLE logo: a cute sable rendered as a 3D point cloud, watched by two stereo
 * cameras placed close together in front of it (like a two-camera rig).
 *
 * The animal is built procedurally from ellipsoids (head, cheek fluff, snout, ears, body, legs),
 * each sampled as surface points with a color and a normal; points hidden inside another part are
 * dropped. Each frame the cloud is rotated, depth-sorted and splatted with simple shading.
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
  function hex(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }

  var C = {
    cream: hex('#f3ece0'), white: hex('#fbf8f2'), tan: hex('#d4b07a'), gold: hex('#c19152'),
    brown: hex('#7a5a3e'), dark: hex('#3f2d22'), earIn: hex('#8b7462'), black: hex('#141012')
  };

  // part: center c, radii r, optional rotation about z (rz), color function, tag
  var parts = [
    { tag: 'body', c: [0, -0.08, -0.2], r: [0.42, 0.5, 0.56], n: 1870, col: function (p) {
      var t = Math.max(0, Math.min(1, (0.25 - p[1]) / 0.8));
      var base = mix(C.tan, C.gold, t);
      return p[2] > 0.05 && Math.abs(p[0]) < 0.24 && p[1] > -0.35 ? mix(base, C.cream, 0.45) : base;
    } },
    { tag: 'hip', c: [0, -0.32, -0.62], r: [0.38, 0.36, 0.32], n: 646, col: function () { return C.gold; } },
    { tag: 'head', c: [0, 0.55, 0.12], r: [0.4, 0.35, 0.36], n: 1530, col: function (p) {
      var t = Math.max(0, Math.min(1, (Math.abs(p[0]) - 0.22) / 0.2));
      return mix(C.cream, C.tan, t * 0.55);
    } },
    { tag: 'cheek', c: [-0.25, 0.43, 0.14], r: [0.25, 0.22, 0.26], n: 510, col: function () { return C.cream; } },
    { tag: 'cheek', c: [0.25, 0.43, 0.14], r: [0.25, 0.22, 0.26], n: 510, col: function () { return C.cream; } },
    { tag: 'snout', c: [0, 0.42, 0.45], r: [0.15, 0.115, 0.19], n: 442, col: function () { return C.white; } },
    { tag: 'ear', c: [-0.29, 0.9, 0.02], r: [0.13, 0.2, 0.05], rz: 0.3, taper: 0.55, n: 289, col: earCol },
    { tag: 'ear', c: [0.29, 0.9, 0.02], r: [0.13, 0.2, 0.05], rz: -0.3, taper: 0.55, n: 289, col: earCol },
    { tag: 'legL', c: [-0.2, -0.32, 0.3], r: [0.12, 0.26, 0.13], rx: -0.9, n: 374, col: legCol },
    { tag: 'legR', c: [0.2, -0.62, 0.14], r: [0.12, 0.28, 0.13], n: 374, col: legCol },
    { tag: 'pawL', c: [-0.21, -0.2, 0.52], r: [0.13, 0.09, 0.12], n: 204, col: function () { return C.dark; } },
    { tag: 'pawR', c: [0.2, -0.9, 0.24], r: [0.13, 0.07, 0.14], n: 204, col: function () { return C.dark; } },
    { tag: 'hindL', c: [-0.32, -0.66, -0.56], r: [0.13, 0.22, 0.15], n: 238, col: legCol },
    { tag: 'hindR', c: [0.32, -0.66, -0.56], r: [0.13, 0.22, 0.15], n: 238, col: legCol },
    { tag: 'eye', c: [-0.165, 0.6, 0.45], r: [0.06, 0.066, 0.038], n: 102, col: function () { return C.black; } },
    { tag: 'eye', c: [0.165, 0.6, 0.45], r: [0.06, 0.066, 0.038], n: 102, col: function () { return C.black; } },
    { tag: 'nose', c: [0, 0.462, 0.625], r: [0.052, 0.038, 0.036], n: 102, col: function () { return hex('#2b1d1f'); } }
  ];
  function earCol(p, local) { return local[2] > 0.2 && Math.abs(local[0]) < 0.6 && local[1] < 0.75 ? C.earIn : C.cream; }
  function legCol(p) { return mix(C.brown, C.dark, Math.max(0, Math.min(1, (-0.35 - p[1]) / 0.5))); }

  function rotZ(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]; }
  function rotX(v, a) { var c = Math.cos(a), s = Math.sin(a); return [v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c]; }
  function inside(part, p, slack) {
    var d = [p[0] - part.c[0], p[1] - part.c[1], p[2] - part.c[2]];
    if (part.rz) d = rotZ(d, -part.rz);
    if (part.rx) d = rotX(d, -part.rx);
    var q = (d[0] / part.r[0]) * (d[0] / part.r[0]) + (d[1] / part.r[1]) * (d[1] / part.r[1]) + (d[2] / part.r[2]) * (d[2] / part.r[2]);
    return q < slack;
  }

  // sample every part's surface; drop points buried inside another part
  var pts = [];
  var DENSITY = 1100;  // points per unit^2 of surface
  function area(r) { var a = r[0], b = r[1], c = r[2], k = 1.6075; return 4 * Math.PI * Math.pow((Math.pow(a * b, k) + Math.pow(a * c, k) + Math.pow(b * c, k)) / 3, 1 / k); }
  parts.forEach(function (part, pi) {
    var small = part.tag === 'eye' || part.tag === 'nose';
    var count = small ? part.n : Math.round(area(part.r) * DENSITY * (part.taper ? 0.8 : 1));
    for (var i = 0; i < count; i++) {
      var y = 1 - 2 * (i + 0.5) / count, ring = Math.sqrt(1 - y * y), th = i * 2.399963 + rand() * 0.3;
      var fluff = small ? 1 : 1 + (rand() - 0.5) * 0.12;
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
      var nl = Math.hypot(nrm[0], nrm[1], nrm[2]);
      pts.push({ p: p, n: [nrm[0] / nl, nrm[1] / nl, nrm[2] / nl], col: part.col(p, local), tag: part.tag, small: small });
    }
  });
  // eye and nose highlights
  [[-0.145, 0.63, 0.5], [0.185, 0.63, 0.5], [-0.012, 0.475, 0.662]].forEach(function (p, i) {
    pts.push({ p: p, n: [0, 0, 1], col: i < 2 ? [255, 255, 255] : [120, 96, 98], tag: i < 2 ? 'eye' : 'nose', small: true, glint: true });
  });

  // two stereo cameras close together in front of the face, both aimed at the head
  var target = [0, 0.52, 0.32];
  var cams = [
    { pos: [-0.22, 0.02, 1.4], col: '185,166,255' },
    { pos: [0.22, 0.02, 1.4], col: '246,168,98' }
  ];
  cams.forEach(function (cam) {
    var f = [target[0] - cam.pos[0], target[1] - cam.pos[1], target[2] - cam.pos[2]], fl = Math.hypot(f[0], f[1], f[2]);
    f = [f[0] / fl, f[1] / fl, f[2] / fl];
    var right = [f[2], 0, -f[0]], rl = Math.hypot(right[0], right[2]); right = [right[0] / rl, 0, right[2] / rl];
    var up = [right[1] * f[2] - right[2] * f[1], right[2] * f[0] - right[0] * f[2], right[0] * f[1] - right[1] * f[0]];
    var dist = 0.26, hw = 0.13, hh = 0.095;
    cam.corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(function (s) {
      return [cam.pos[0] + f[0] * dist + right[0] * hw * s[0] + up[0] * hh * s[1],
              cam.pos[1] + f[1] * dist + right[1] * hw * s[0] + up[1] * hh * s[1],
              cam.pos[2] + f[2] * dist + right[2] * hw * s[0] + up[2] * hh * s[1]];
    });
  });

  var light = [-0.35, 0.55, 0.76];
  var t0 = performance.now(), visible = true, raf = 0;

  function draw(now) {
    raf = 0;
    var t = reduced.matches ? 1.2 : (now - t0) / 1000;
    var dpr = Math.min(window.devicePixelRatio || 1, 2), cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (!cw) return;
    if (canvas.width !== Math.round(cw * dpr)) { canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr); }
    var w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    var yaw = 0.45 * Math.sin(t * 0.45), pitch = 0.22;
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    var D = 5.2, f = Math.min(w, h) * 1.5, ox = w / 2, oy = h * 0.5;
    var blink = (t % 4.2) > 4.02 ? 0.15 : 1;
    var lift = 0.06 * Math.sin(t * 2.2);  // raised front paw bobs
    function proj(p) {
      var x1 = p[0] * cy + p[2] * sy, z1 = -p[0] * sy + p[2] * cy;
      var y2 = p[1] * cp - z1 * sp, z2 = p[1] * sp + z1 * cp, d = D - z2;
      return [ox + f * x1 / d, oy - f * y2 / d, d];
    }
    var lv = [light[0] * cy + light[2] * sy, light[1], -light[0] * sy + light[2] * cy];
    var buf = [];
    for (var i = 0; i < pts.length; i++) {
      var q = pts[i], p = q.p;
      if (q.tag === 'eye') p = [p[0], 0.6 + (p[1] - 0.6) * blink, p[2]];
      else if (q.tag === 'legL' || q.tag === 'pawL') p = [p[0], p[1] + lift, p[2] + lift * 0.5];
      var pr = proj(p);
      // back-face fade: rotated normal's z tells whether the point faces the viewer
      var nz = -q.n[0] * sy * cp + q.n[1] * sp + q.n[2] * cy * cp;
      var shade = q.small ? 1 : 0.55 + 0.45 * Math.max(0, q.n[0] * light[0] + q.n[1] * light[1] + q.n[2] * light[2]);
      buf.push([pr[2], pr[0], pr[1], q, shade, nz]);
    }
    buf.sort(function (a, b) { return b[0] - a[0]; });
    for (var j = 0; j < buf.length; j++) {
      var e = buf[j], q2 = e[3], s = e[4], c = q2.col;
      var r = (q2.small ? 1.25 : 0.85) * dpr * (5.2 / e[0]) * (Math.min(w, h) / (130 * dpr)) * 1.0;
      var a = e[5] < -0.15 && !q2.small ? 0.35 : 0.95;
      ctx.fillStyle = 'rgba(' + Math.round(c[0] * s) + ',' + Math.round(c[1] * s) + ',' + Math.round(c[2] * s) + ',' + a + ')';
      ctx.beginPath(); ctx.arc(e[1], e[2], q2.glint ? r * (q2.tag === 'nose' ? 0.6 : 1.0) : r, 0, 6.283); ctx.fill();
    }
    // cameras: frustum wireframes, the active one brighter with a dashed sightline to the face
    var active = Math.floor(t / 1.6) % 2;
    ctx.lineWidth = 1.2 * dpr;
    cams.forEach(function (cam, k) {
      var on = reduced.matches || k === active;
      var a = proj(cam.pos), cs = cam.corners.map(proj), tg = proj(target);
      ctx.strokeStyle = 'rgba(' + cam.col + ',' + (on ? 0.95 : 0.45) + ')';
      ctx.fillStyle = 'rgba(' + cam.col + ',' + (on ? 0.22 : 0.08) + ')';
      ctx.beginPath(); cs.forEach(function (c, m) { if (m) ctx.lineTo(c[0], c[1]); else ctx.moveTo(c[0], c[1]); }); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.beginPath(); cs.forEach(function (c) { ctx.moveTo(a[0], a[1]); ctx.lineTo(c[0], c[1]); }); ctx.stroke();
      ctx.fillStyle = 'rgba(' + cam.col + ',1)';
      ctx.beginPath(); ctx.arc(a[0], a[1], 2.2 * dpr, 0, 6.283); ctx.fill();
      if (on) {
        ctx.save(); ctx.setLineDash([3 * dpr, 3 * dpr]); ctx.lineDashOffset = -t * 12 * dpr;
        ctx.strokeStyle = 'rgba(' + cam.col + ',0.6)'; ctx.lineWidth = 0.9 * dpr;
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
