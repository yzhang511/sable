/* SABLE project page: tabs, reconstruction demos, result charts, model diagram, BibTeX copy.
 * Chart numbers are typed in from the paper (arXiv:2609.36217): Fig. 3B / Table 5 (decoding),
 * Fig. 4B-E (encoding), Table 3 (Cheese3D encoding). Edit the arrays below to change them.
 */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var all = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');

  /* ---------- tooltip ---------- */
  var tip = $('tip');
  function showTip(e, html) {
    tip.innerHTML = html; tip.hidden = false;
    var r = tip.getBoundingClientRect(), x = e.clientX + 14, y = e.clientY + 14;
    if (x + r.width > window.innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = e.clientY - r.height - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hideTip() { tip.hidden = true; }
  function bindTip(el, html) {
    el.addEventListener('pointermove', function (e) { showTip(e, html); });
    el.addEventListener('pointerleave', hideTip);
    el.addEventListener('focus', function () {
      var r = el.getBoundingClientRect(); showTip({ clientX: r.right, clientY: r.top }, html);
    });
    el.addEventListener('blur', hideTip);
    el.tabIndex = 0;
  }

  /* ---------- tabs ---------- */
  var tabs = all('[data-tab]');
  var onTab = {};
  function openTab(name) {
    tabs.forEach(function (t) {
      var on = t.dataset.tab === name;
      t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1;
      $(t.dataset.tab).hidden = !on;
    });
    all('.contrib').forEach(function (b) { b.classList.toggle('is-current', b.dataset.open === name); });
    if (onTab[name]) onTab[name]();
  }
  tabs.forEach(function (t, i) {
    t.addEventListener('click', function () { openTab(t.dataset.tab); });
    t.addEventListener('keydown', function (e) {
      var n = tabs.length, j = { ArrowLeft: (i + n - 1) % n, ArrowRight: (i + 1) % n, Home: 0, End: n - 1 }[e.key];
      if (j === undefined) return;
      e.preventDefault(); openTab(tabs[j].dataset.tab); tabs[j].focus();
    });
  });
  all('.contrib').forEach(function (b) {
    b.addEventListener('click', function () {
      openTab(b.dataset.open);
      $('demos').scrollIntoView({ behavior: reduced.matches ? 'auto' : 'smooth' });
    });
  });
  all('.contrib')[0].classList.add('is-current');

  function segGroup(root, attr, cb) {
    var btns = all('[data-' + attr + ']', root);
    btns.forEach(function (b) {
      b.addEventListener('click', function () {
        btns.forEach(function (o) { var on = o === b; o.classList.toggle('is-active', on); o.setAttribute('aria-pressed', on); });
        cb(b.dataset[attr]);
      });
    });
  }

  /* ---------- reconstructions (real data) ---------- */
  var Cloud = window.SableCloud;
  var teaser = new Cloud.View($('teaser-cloud'), { spin: true, yaw: 0.45, pitch: 0.14, zoom: 1.3 });
  var recon = new Cloud.View($('recon-cloud'), { showCams: true, yaw: 0.45, pitch: 0.14, zoom: 1.0 });
  var manifest = null, sessions = [], cur = 0, frame = 0, playing = false, lastStep = 0;

  function setStatus(id, text) { var el = $(id); el.textContent = text || ''; el.hidden = !text; }

  function showInputs(prefix, meta, idx) {
    var f = meta.frames[idx];
    $(prefix + '-left').src = f.left; $(prefix + '-right').src = f.right;
  }

  // preload the input frames so frame stepping never flashes
  function preload(meta) { meta.frames.forEach(function (f) { new Image().src = f.left; new Image().src = f.right; }); }

  Cloud.load().then(function (m) {
    manifest = m;
    var seg = $('mouse-seg');
    m.sessions.forEach(function (s, i) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'seg-btn' + (i ? '' : ' is-active');
      b.dataset.mouse = i; b.setAttribute('aria-pressed', !i);
      b.textContent = s.label;
      b.title = 'IBL session ' + s.session.slice(0, 8);
      seg.appendChild(b);
    });
    segGroup(seg, 'mouse', function (v) { selectMouse(+v); });
    $('recon-frame').max = m.sessions[0].frames.length - 1;
    return Cloud.loadSession(m.sessions[0]);
  }).then(function (data) {
    sessions[0] = data;
    preload(data.meta);
    teaser.setSession(data, 0);
    recon.setSession(data, 0);
    showInputs('teaser', data.meta, 0);
    showInputs('recon', data.meta, 0);
    setArchImages(data.meta);
    setStatus('teaser-status'); setStatus('recon-status');
    startTeaserCycle(data);
  }).catch(function (err) {
    console.error(err);
    setStatus('teaser-status', 'Could not load the reconstruction (serve the page over http).');
    setStatus('recon-status', 'Could not load the reconstruction.');
  });

  // teaser: step through the moments of mouse A every few seconds, tweening the cloud
  function startTeaserCycle(data) {
    if (reduced.matches) return;
    var k = 0;
    setInterval(function () {
      if (document.hidden || !teaser.visible) return;
      k = (k + 1) % data.frames.length;
      teaser.setFrame(k);
      showInputs('teaser', data.meta, k);
    }, 3200);
  }

  function selectMouse(i) {
    cur = i;
    var go = function (data) {
      sessions[i] = data; preload(data.meta);
      frame = Math.min(frame, data.frames.length - 1);
      recon.setSession(data, frame);
      showInputs('recon', data.meta, frame);
      setStatus('recon-status');
      updateFrameOut();
    };
    if (sessions[i]) go(sessions[i]);
    else {
      setStatus('recon-status', 'Loading…');
      Cloud.loadSession(manifest.sessions[i]).then(go).catch(function () { setStatus('recon-status', 'Could not load this mouse.'); });
    }
  }
  function updateFrameOut() {
    var n = sessions[cur] ? sessions[cur].frames.length : 10;
    $('recon-frame').value = frame;
    $('recon-frame-out').value = (frame + 1) + ' / ' + n;
  }
  function setFrame(k) {
    if (!sessions[cur]) return;
    frame = k; recon.setFrame(k); showInputs('recon', sessions[cur].meta, k); updateFrameOut();
  }
  $('recon-frame').addEventListener('input', function () { setFrame(+this.value); });
  function setPlay(on) {
    playing = on;
    $('recon-play').textContent = on ? 'Pause' : 'Play';
    $('recon-play').setAttribute('aria-pressed', on);
  }
  $('recon-play').addEventListener('click', function () { setPlay(!playing); lastStep = 0; });
  setInterval(function () {
    if (!playing || !sessions[cur] || $('recon').hidden) return;
    setFrame((frame + 1) % sessions[cur].frames.length);
  }, 1400);
  segGroup($('recon'), 'color', function (v) { recon.set('colorMode', v); });
  $('show-cams').addEventListener('change', function () { recon.set('showCams', this.checked); });
  $('recon-reset').addEventListener('click', function () { recon.resetView(); });
  onTab.recon = function () { recon.dirty = true; recon._kick(); };
  onTab.decoding = function () { setPlay(false); };
  onTab.encoding = function () { setPlay(false); };

  /* ---------- charts ---------- */
  // decoding (Fig. 3B; SE from Table 5; session average from Table 4)
  var DEC = [
    { name: 'ResNet AE', note: 'ResNet-18 autoencoder', psnr: 21.013, psnrSe: 0.015, ssim: 0.853 },
    { name: 'BEAST', note: 'ViT-B masked autoencoder', psnr: 21.659, psnrSe: 0.009, ssim: 0.858 },
    { name: 'SABLE', note: 'multi-view transformer + Gaussian decoder', psnr: 22.355, psnrSe: 0.014, ssim: 0.893, ours: true }
  ];
  var DEC_REF = { psnr: 21.54, ssim: 0.889, label: 'session-average image' };
  var DEC_AXIS = { psnr: [20, 23, 1, ' dB'], ssim: [0.84, 0.90, 0.02, ''] };

  function hbars(el, rows, o) {
    // o: {min, max, step, fmt, unit, ref}
    el.innerHTML = '';
    var span = o.max - o.min, pos = function (v) { return Math.max(0, Math.min(100, (v - o.min) / span * 100)); };
    var plot = document.createElement('div'); plot.className = 'hb-plot';
    rows.forEach(function (r) {
      var row = document.createElement('div');
      row.className = 'hb-row' + (r.ours ? ' is-ours' : '') + (r.hatch ? ' is-hatch' : '');
      row.innerHTML = '<span class="hb-name">' + r.name + '</span><span class="hb-track"><span class="hb-bar"></span></span><span class="hb-val">' + o.fmt(r.v) + (r.se ? '<span class="se"> ± ' + o.fmt(r.se) + '</span>' : '') + '</span>';
      plot.appendChild(row);
      var bar = row.querySelector('.hb-bar');
      requestAnimationFrame(function () { requestAnimationFrame(function () { bar.style.width = pos(r.v) + '%'; }); });
      bindTip(row, '<b>' + r.name + '</b>' + (r.note ? '<span class="tip-sub">' + r.note + '</span>' : '') + '<span class="tip-val">' + o.fmt(r.v) + o.unit + (r.se ? ' ± ' + o.fmt(r.se) + ' SE' : '') + '</span>');
    });
    el.appendChild(plot);
    var axis = document.createElement('div'); axis.className = 'hb-row hb-axis';
    var ticks = '';
    for (var t = o.min; t <= o.max + 1e-9; t += o.step) ticks += '<span class="hb-tick" style="left:' + pos(t) + '%">' + o.fmt(t, true) + '</span><span class="hb-grid" style="left:' + pos(t) + '%"></span>';
    if (o.ref) ticks += '<span class="hb-ref" style="left:' + pos(o.ref.v) + '%" title="' + o.ref.label + '"></span>';
    axis.innerHTML = '<span class="hb-name"></span><span class="hb-track">' + ticks + '</span><span class="hb-val"></span>';
    el.appendChild(axis);
    // gridlines + reference line span the whole plot
    var overlay = axis.querySelector('.hb-track');
    plot.style.setProperty('--grid-n', 0);
    all('.hb-grid, .hb-ref', overlay).forEach(function (g) { g.style.height = (plot.offsetHeight + 4) + 'px'; });
    if (o.ref) {
      var lbl = document.createElement('span'); lbl.className = 'hb-ref-label'; lbl.style.left = pos(o.ref.v) + '%';
      lbl.textContent = o.ref.label; overlay.appendChild(lbl);
    }
  }

  function drawDec(metric) {
    var isP = metric === 'psnr', ax = DEC_AXIS[metric];
    hbars($('dec-bars'), DEC.map(function (d) {
      return { name: d.name, note: d.note, ours: d.ours, v: d[metric], se: isP ? d.psnrSe : 0 };
    }), {
      min: ax[0], max: ax[1], step: ax[2], unit: ax[3],
      fmt: isP ? function (v, tick) { return tick ? v.toFixed(0) : v.toFixed(3); } : function (v) { return v.toFixed(3); },
      ref: { v: DEC_REF[metric], label: DEC_REF.label }
    });
    $('dec-foot').textContent = isP
      ? 'Axis starts at 20 dB. SABLE gains +0.70 dB over BEAST and +1.34 dB over ResNet AE. The dashed line is a session-average image with no frame-specific information.'
      : 'Axis starts at 0.84. SSIM measures structural similarity to the ground-truth frame. The dashed line is a session-average image.';
  }
  segGroup($('decoding'), 'metric', drawDec);

  // encoding (Fig. 4B)
  var ENC = [
    { name: 'DINOv3', note: 'pretrained 2D semantic features', v: 0.153 },
    { name: 'SABLE w/o geom', note: 'same model, no geometric loss', v: 0.168, hatch: true },
    { name: 'SABLE', note: 'full model, 3D embeddings', v: 0.182, ours: true }
  ];
  function drawEnc() {
    hbars($('enc-bars'), ENC, { min: 0, max: 0.2, step: 0.05, unit: ' bits/spike', fmt: function (v, t) { return t ? v.toFixed(2) : v.toFixed(3); } });
  }

  // per-session dumbbells (Fig. 4C, neuron-averaged)
  var SESS = [['Session 1', 0.19, 0.23], ['Session 2', 0.14, 0.17], ['Session 3', 0.12, 0.14]];
  function drawSessions() {
    var el = $('enc-sessions'), lo = 0.1, hi = 0.25, pos = function (v) { return (v - lo) / (hi - lo) * 100; };
    var html = '';
    SESS.forEach(function (s) {
      html += '<div class="db-row" data-tip="' + s[0] + '|' + s[1] + '|' + s[2] + '"><span class="db-name">' + s[0] + '</span><span class="db-track">' +
        '<span class="db-line" style="left:' + pos(s[1]) + '%;width:' + (pos(s[2]) - pos(s[1])) + '%"></span>' +
        '<span class="db-dot dino" style="left:' + pos(s[1]) + '%"></span><span class="db-dot sable" style="left:' + pos(s[2]) + '%"></span>' +
        '</span><span class="db-val">+' + (s[2] - s[1]).toFixed(2) + '</span></div>';
    });
    html += '<div class="db-row db-axis"><span class="db-name"></span><span class="db-track">';
    for (var t = 0.1; t <= 0.2501; t += 0.05) html += '<span class="hb-tick" style="left:' + pos(t) + '%">' + t.toFixed(2) + '</span>';
    html += '</span><span class="db-val"></span></div>';
    el.innerHTML = html;
    all('.db-row[data-tip]', el).forEach(function (r) {
      var p = r.dataset.tip.split('|');
      bindTip(r, '<b>' + p[0] + '</b><span class="tip-val">DINOv3 ' + p[1] + ' · SABLE ' + p[2] + ' bits/spike</span>');
    });
  }

  // body-part bars (Fig. 4E)
  var PARTS = [['Whisker pad', 0.120, 0.095], ['Paws', 0.054, 0.040]];
  function drawParts() {
    var el = $('enc-parts'), max = 0.15, html = '<div class="vb-plot">';
    [0, 0.05, 0.10, 0.15].forEach(function (t) { html += '<span class="vb-grid" style="bottom:' + (t / max * 100) + '%"><i>' + t.toFixed(2) + '</i></span>'; });
    PARTS.forEach(function (p) {
      html += '<div class="vb-group"><div class="vb-bars">' +
        '<span class="vb-bar sable" data-h="' + (p[1] / max * 100) + '" data-tip="' + p[0] + ' · 3D-tuned neurons|' + p[1].toFixed(3) + '"><b>' + p[1].toFixed(3) + '</b></span>' +
        '<span class="vb-bar rest" data-h="' + (p[2] / max * 100) + '" data-tip="' + p[0] + ' · other neurons|' + p[2].toFixed(3) + '"><b>' + p[2].toFixed(3) + '</b></span>' +
        '</div><span class="vb-name">' + p[0] + '</span></div>';
    });
    el.innerHTML = html + '</div>';
    all('.vb-bar', el).forEach(function (b) {
      var p = b.dataset.tip.split('|');
      bindTip(b, '<b>' + p[0] + '</b><span class="tip-val">' + p[1] + ' bits/spike</span>');
      requestAnimationFrame(function () { requestAnimationFrame(function () { b.style.height = b.dataset.h + '%'; }); });
    });
  }

  // Cheese3D encoding (Table 3, mean ± SE over 8 neurons)
  function drawCheese() {
    hbars($('cheese-bars'), [
      { name: 'ResNet AE', v: 0.603, se: 0.144 },
      { name: 'BEAST', v: 0.452, se: 0.088 },
      { name: 'SABLE', v: 0.655, se: 0.146, ours: true }
    ], { min: 0, max: 0.8, step: 0.2, unit: ' bits/spike', fmt: function (v, t) { return t ? v.toFixed(1) : v.toFixed(3); } });
  }

  var drawn = {};
  onTab.decoding = (function (prev) { return function () { prev(); if (!drawn.dec) { drawn.dec = 1; drawDec('psnr'); } }; })(onTab.decoding);
  onTab.encoding = (function (prev) { return function () { prev(); if (!drawn.enc) { drawn.enc = 1; drawEnc(); drawSessions(); drawParts(); } }; })(onTab.encoding);
  var cheeseIO = 'IntersectionObserver' in window ? new IntersectionObserver(function (es) {
    if (es[0].isIntersecting) { drawCheese(); cheeseIO.disconnect(); }
  }, { rootMargin: '0px 0px -10% 0px' }) : null;
  if (cheeseIO) cheeseIO.observe($('cheese-bars')); else drawCheese();
  window.addEventListener('resize', function () {
    if (drawn.dec) drawDec(all('[data-metric].is-active')[0].dataset.metric);
    if (drawn.enc) drawEnc();
    drawCheese();
  });

  /* ---------- model diagram ---------- */
  var STAGES = {
    inputs: ['Two input views', 'Synchronized frames from the left and right IBL cameras, resized to 320 × 320 and split into 16-pixel patches. The views overlap only around the nose, forepaws and wheel.', 'Video frames, no camera calibration', 'Image patches (400 per view)', 'inputs'],
    dino: ['DINOv3 encoder', 'A DINOv3 ViT-B turns each view into semantic image tokens, plus a per-view [CLS] summary token.', 'Image patches', 'Semantic tokens (768-d)', null],
    camf: ['Multi-view transformer f', 'An E-RayZer-style transformer alternates within-view and cross-view attention. It reads prepended camera tokens and predicts each camera’s intrinsics and extrinsics.', 'Image tokens of both views', 'Camera poses and intrinsics', null],
    rays: ['Plücker ray maps', 'The predicted cameras become one Plücker ray per patch. These rays tell the network where each pixel looks in 3D.', 'Predicted cameras', 'Ray tokens', null],
    fuse: ['Fuse and mask', 'An MLP fuses image and ray tokens. Patches are then masked with learnable mask tokens across both views. E-RayZer masks whole views, but with only two views, dropping one leaves too little geometry and the model collapses to 2D.', 'Semantic and ray tokens', 'Masked token sequence', null],
    h: ['Multi-view transformer h', 'A second multi-view transformer produces 3D-aware patch embeddings. They are the behavioral representation used for neural encoding and decoding. Both transformers start from a pretrained E-RayZer model.', 'Masked token sequence', '3D patch embeddings', null],
    g: ['Gaussian decoder g', 'A lightweight linear decoder upsamples each patch embedding into per-pixel 3D Gaussians. Each Gaussian has a position, rotation (quaternion), scale, opacity and spherical-harmonic color.', '3D patch embeddings', 'One Gaussian per pixel', null],
    cloud: ['Predicted point cloud', 'An explicit and interpretable 3D point cloud of the animal and the rig. It is the same kind of output shown in the demos above.', 'Gaussian parameters', '3D point cloud', null],
    render: ['Differentiable renderer', 'Gaussian splatting projects the cloud into both cameras with the predicted poses, producing rendered views.', 'Point cloud and predicted cameras', 'Rendered views', 'render'],
    recon: ['Reconstruction + perceptual loss', 'A masked pixel-level L2 loss plus an L1 loss on VGG-19 features compare the rendered views with the real frames.', 'Rendered and target views', 'Training signal', null],
    priors: ['Depth and keypoint priors', 'Video Depth Anything gives monocular depth for each view. Lightning Pose keypoints (nose, paws) give cross-view correspondences. Both models are frozen, off-the-shelf tools.', 'Each input view', 'Depth maps and keypoints', 'depth'],
    merge: ['Lift and merge', 'Each pixel is lifted to a pseudo-3D point (x, y, depth). For each frame, the Kabsch algorithm finds the rigid transform that aligns the keypoints across views. The two clouds are then merged.', 'Depth maps and keypoints', 'Merged pseudo point cloud', null],
    pseudo: ['Pseudo point cloud', 'A rough but geometry-consistent 3D target. It is used only during training. At test time SABLE needs just the two images.', 'Lifted and aligned points', 'Geometric target', null],
    geom: ['Geometric loss', 'The geometric loss is the mean squared distance between the predicted and pseudo point clouds, after both are normalized for translation and scale. Without it, rendered views score higher (26.9 vs 26.0 dB PSNR) but the 3D structure degenerates.', 'Predicted and pseudo point clouds', 'Training signal', null]
  };
  var ORDER = ['inputs', 'dino', 'camf', 'rays', 'fuse', 'h', 'g', 'cloud', 'render', 'recon', 'priors', 'merge', 'pseudo', 'geom'];
  var archMeta = null;
  function setArchImages(meta) {
    archMeta = meta;
    var f = meta.frames[0];
    $('arch-left').setAttribute('href', f.left); $('arch-right').setAttribute('href', f.right);
    selectStage(currentStage);
  }
  var currentStage = 'inputs';
  var nodes = all('.arch-svg .node');
  var steps = $('arch-steps');
  ORDER.forEach(function (k, i) {
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'step'; b.dataset.step = k;
    b.textContent = (i + 1) + ' · ' + STAGES[k][0];
    b.addEventListener('click', function () { selectStage(k); });
    steps.appendChild(b);
  });
  function media(kind) {
    if (!kind || !archMeta) return '';
    var f = archMeta.frames[0], base = f.left.replace(/_left\.jpg$/, '');
    var pair = function (a, b, cap) { return '<figure><div class="mm-pair"><img src="' + a + '" alt=""><img src="' + b + '" alt=""></div><figcaption>' + cap + '</figcaption></figure>'; };
    if (kind === 'inputs') return pair(f.left, f.right, 'Held-out mouse A, left and right cameras');
    if (kind === 'depth') return pair(base + '_depth_left.jpg', base + '_depth_right.jpg', 'Video Depth Anything depth, the same frame');
    if (kind === 'render') return pair(base + '_render_left.jpg', base + '_render_right.jpg', 'SABLE renders of the same frame');
    return '';
  }
  function selectStage(k) {
    currentStage = k;
    var s = STAGES[k];
    nodes.forEach(function (n) { var on = n.dataset.stage === k; n.classList.toggle('is-on', on); n.setAttribute('aria-pressed', on); });
    all('.step', steps).forEach(function (b) { b.classList.toggle('is-on', b.dataset.step === k); });
    $('model-title').textContent = s[0];
    $('model-desc').textContent = s[1];
    $('model-in').textContent = s[2];
    $('model-out').textContent = s[3];
    $('model-media').innerHTML = media(s[4]);
    $('model-info').classList.toggle('has-media', !!s[4]);
  }
  nodes.forEach(function (n) {
    n.addEventListener('click', function () { selectStage(n.dataset.stage); });
    n.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectStage(n.dataset.stage); } });
  });
  selectStage('inputs');

  /* ---------- BibTeX copy ---------- */
  document.querySelector('.copy-btn').addEventListener('click', function () {
    var btn = this, label = btn.querySelector('span'), text = $('bibtex-code').textContent;
    var done = function () {
      label.textContent = 'Copied!'; btn.classList.add('copied');
      setTimeout(function () { label.textContent = 'Copy'; btn.classList.remove('copied'); }, 1600);
    };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done);
    else {
      var ta = document.createElement('textarea'); ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select(); try { document.execCommand('copy'); done(); } catch (e) { /* ignore */ } ta.remove();
    }
  });

  /* ---------- float sections up as they enter the viewport ---------- */
  var rises = all('.rise');
  if (!('IntersectionObserver' in window)) rises.forEach(function (e) { e.classList.add('in'); });
  else {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { threshold: 0, rootMargin: '0px 0px -12% 0px' });
    rises.forEach(function (e) { io.observe(e); });
  }
})();
