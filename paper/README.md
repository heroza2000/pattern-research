# Paper

`paper.html` + `ieee.css` is the source. The PDF is built with WeasyPrint:

    weasyprint paper/paper.html "paper/Ozagho - PATTERN v1.0.pdf"

Figures are copied from `figures/` into `figs/` by hand, or regenerate them
first with `python scripts/make_figures.py`.

The stylesheet is the two-column IEEE template shared with the companion
repositories. Do not restyle it here; a change belongs in all of them or none.
