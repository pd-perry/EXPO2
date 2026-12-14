EXPO2 project website
=====================

This is a static website. No build step or package installation is required.

Preview:
  Open a terminal in this folder and run:
  python3 -m http.server 8000
  Then open http://localhost:8000

Deploy:
  Upload this folder's contents to a static host. index.html must be at the
  site's root (or the root of its chosen subdirectory).

Contents:
  index.html                 Page text, authors, links, and figures
  expo-ft.css / project.css  Styling
  project.js                 Navigation and math initialization
  assets/                    Nine figures and local KaTeX files/fonts/license

Google Fonts loads from the internet; system fallback fonts remain available.
Math rendering and all figures are included locally.
Paper and arXiv buttons link to arXiv 2612.09497; Code links to github.com/pd-perry/EXPO2.
BibTeX is taken from the code repository README.

Old PDFs, unused PNG diagrams, and local provenance files are excluded.
