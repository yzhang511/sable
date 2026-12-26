/* SABLE project page: tabs, result charts, model diagram, BibTeX copy.
 * Chart numbers are typed in from the paper (arXiv:2609.36217): Fig. 4B
 * (encoding). Edit the array below to change them.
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
  // Match corresponding cards even when headings wrap or the cards stack.
  var decodeCards = all('#dec-grid > .chart-card');
  window.addEventListener('resize', function () {
    decodeCards.forEach(function (card) { card.style.minHeight = ''; });
  });
  function openTab(name) {
    if (name === 'decoding' && !$('encoding').hidden) {
      all('#encoding .enc-grid > .chart-card').forEach(function (card, i) {
        decodeCards[i].style.minHeight = card.getBoundingClientRect().height + 'px';
      });
    }
    tabs.forEach(function (t) {
      var on = t.dataset.tab === name;
      t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1;
      $(t.dataset.tab).hidden = !on;
    });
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

  /* ---------- charts ---------- */
  function vbars(el, rows, o) {
    // o: {max, step, fmt, unit}
    var pct = function (v) { return Math.max(0, Math.min(100, (v - (o.min || 0)) / (o.max - (o.min || 0)) * 100)); };
    el.innerHTML = '';
    var plot = document.createElement('div'); plot.className = 'vb-plot';
    for (var t = o.min || 0; t <= o.max + 1e-9; t += o.step) {
      plot.insertAdjacentHTML('beforeend', '<span class="vb-grid" style="bottom:' + pct(t) + '%"><i>' + o.fmt(t, true) + '</i></span>');
    }
    rows.forEach(function (r) {
      var col = document.createElement('div');
      col.className = 'vb-col' + (r.ours ? ' is-ours' : '') + (r.hatch ? ' is-hatch' : '');
      col.innerHTML = '<span class="vb-bar"><b>' + o.fmt(r.v) + '</b></span><span class="vb-name">' + r.name + '</span>';
      plot.appendChild(col);
      var bar = col.querySelector('.vb-bar');
      requestAnimationFrame(function () { requestAnimationFrame(function () { bar.style.height = pct(r.v) + '%'; }); });
      if (r.paper) {
        bar.tabIndex = 0;
        bar.setAttribute('aria-label', r.note + ', paper available');
        var card = document.createElement('span');
        card.className = 'vb-paper';
        card.textContent = r.note;
        var link = document.createElement('a');
        link.href = r.paper.url;
        link.textContent = r.paper.title;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        card.appendChild(link);
        bar.appendChild(card);
        bar.addEventListener('keydown', function (event) {
          if (event.key === 'Escape') {
            bar.focus();
            card.hidden = true;
          }
        });
        bar.addEventListener('mouseenter', function () { card.hidden = false; });
        bar.addEventListener('focus', function () { card.hidden = false; });
      } else if (!o.noTooltip && r.note) bindTip(bar, '<span class="benchmark-annotation">' + r.note + '</span>');
    });
    el.appendChild(plot);
    if (o.axis) {
      el.insertAdjacentHTML('afterbegin', '<span class="vb-axis"><span class="vb-axis-text">' + o.axis + '</span><span class="vb-axis-arrow" aria-label="Higher = better neural prediction">↑</span></span>');
      bindTip(el.querySelector('.vb-axis-arrow'), 'Higher = better neural prediction');
    }
  }

  // Fig. 3B and Table 5. Standard errors are available for PSNR only.
  function benchmark(metric) {
    var psnr = metric === 'PSNR';
    var rows = [['ResNet AE', 21.013, .015, .853], ['BEAST', 21.659, .009, .858], ['SABLE', 22.355, .014, .893]];
    vbars($('dec-bars'), rows.map(function (row) {
      var value = row[psnr ? 1 : 3];
      return {name: row[0], ours: row[0] === 'SABLE', v: value,
        paper: row[0] === 'BEAST' ? {
          title: 'Animal behavioral analysis and neural encoding with transformer-based self-supervised pretraining',
          url: 'https://proceedings.iclr.cc/paper_files/paper/2026/hash/bee43378b65ec195a67f24709469dcaf-Abstract-Conference.html'
        } : null,
        note: row[0] === 'BEAST' && row[0] + ' · ' + value + (psnr ? ' ± ' + row[2] + ' dB (SE)' : ' SSIM')};
    }), {min: psnr ? 20 : .84, max: psnr ? 23 : .91, step: psnr ? 1 : .02,
      fmt: function (v, tick) { return v.toFixed(tick ? (psnr ? 0 : 2) : 3); }});
    $('dec-note').textContent = (psnr ? 'peak signal-to-noise ratio (db)' : 'structural similarity') + ' · higher is better';
  }
  all('#dec-metrics button').forEach(function (btn, i, buttons) {
    btn.onclick = function () {
      buttons.forEach(function (b) { b.setAttribute('aria-pressed', b === btn); });
      benchmark(btn.textContent);
    };
  });
  benchmark($('dec-metrics').querySelector('[aria-pressed=true]').textContent);

  // encoding (Fig. 4B)
  var ENC = [
    { name: 'DINOv3', note: '2D behavioral semantics with strong visual pretraining', v: 0.153 },
    { name: 'SABLE w/o 3D supervision', note: 'Same architecture without 3D supervision', v: 0.168, hatch: true },
    { name: 'SABLE', note: '3D behavioral structure', v: 0.182, ours: true }
  ];
  function drawEnc() {
    vbars($('enc-bars'), ENC, { noTooltip: false, axis: 'Bits per spike', max: 0.2, step: 0.05, unit: ' bits/spike', fmt: function (v, t) { return t ? v.toFixed(2) : v.toFixed(3); } });
  }

  var drawn = {};
  onTab.encoding = function () { if (!drawn.enc) { drawn.enc = 1; drawEnc(); } };
  openTab('encoding');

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
