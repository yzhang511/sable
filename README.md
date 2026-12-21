# SABLE project page

Static GitHub Pages site for the SABLE paper
(*Sparse-View Interpretable 3D Animal Behavior Representations for Neural Encoding and Decoding*,
[arXiv:2609.36217](https://arxiv.org/abs/2609.36217); code: https://github.com/Xinming-Dai/sable).
No build step: edit, commit, push, and Pages redeploys. `.nojekyll` stops Jekyll processing.

## Files

- `index.html`: the whole page (hero, teaser, contributions, result tabs, model diagram, Cheese3D, BibTeX).
- `static/style.css`: all styles (same visual language as the NeuroLens page).
- `static/cloud.js`: z-buffered point-cloud viewer for the real SABLE reconstructions.
- `static/site.js`: tabs, demos, charts and the clickable model diagram. Chart numbers are typed in
  from the paper (Fig. 3B / Table 5, Fig. 4B-E, Tables 1 and 3); edit the arrays at the top of each block.
- `static/data/`: quantized point clouds (`clouds.json` + one `.bin` per held-out IBL session).
- `static/images/ibl/`: the input frames (and depth / render examples) for those clouds.
- `static/images/paper/`: crops of paper figures.
- `tools/build_assets.py`: regenerates `static/data`, `static/images/ibl` and `static/images/paper` from
  the SABLE zero-shot inference outputs (checkpoint 21047248, held-out sessions 4b00df29 and 781b35fd)
  and the paper PDF: `python tools/build_assets.py --pdf sable.pdf` (needs numpy, Pillow, PyMuPDF).

Bump the `?v=` cache-busters in `index.html` when you change a static file.

## Local preview

```
python -m http.server 8000   # then open http://localhost:8000
```
The point clouds are fetched, so opening `index.html` directly from disk will not load them.
