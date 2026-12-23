/* SABLE project page: tabs, result charts, model diagram, BibTeX copy.
 * Chart numbers are typed in from the paper (arXiv:2609.36217): Fig. 4B, 4E
 * (encoding). Edit the arrays below to change them.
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
      // offsetTop ignores the .rise slide-in transform, so the tabs land at the top even before it has run
      var sec = $('demos'), top = sec.getBoundingClientRect().top + window.scrollY + $('results').offsetTop - sec.offsetTop;
      window.scrollTo({ top: top - 16, behavior: reduced.matches ? 'auto' : 'smooth' });
    });
  });

  /* ---------- charts ---------- */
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

  // encoding (Fig. 4B)
  var ENC = [
    { name: 'DINOv3', note: 'pretrained 2D semantic features', v: 0.153 },
    { name: 'SABLE w/o geom', note: 'same model, no geometric loss', v: 0.168, hatch: true },
    { name: 'SABLE', note: 'full model, 3D embeddings', v: 0.182, ours: true }
  ];
  function drawEnc() {
    hbars($('enc-bars'), ENC, { min: 0, max: 0.2, step: 0.05, unit: ' bits/spike', fmt: function (v, t) { return t ? v.toFixed(2) : v.toFixed(3); } });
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

  var drawn = {};
  onTab.encoding = function () { if (!drawn.enc) { drawn.enc = 1; drawEnc(); drawParts(); } };
  openTab('encoding');
  window.addEventListener('resize', function () {
    if (drawn.enc) drawEnc();
  });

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
