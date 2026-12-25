# Building the paper with the SIAM class

`main.tex` and `supplement.tex` use SIAM's LaTeX class `siamart250211` (SIAM macro package,
February 2025) with the options `review,hidelinks,onefignum,onetabnum`; the supplement adds
`supplement`. The `review` option prints line numbers, which SIAM asks for at submission.

SIAM's license allows the class file to be distributed only together with the whole macro
distribution, so `siamart250211.cls` and `siamplain.bst` are not part of this repository
(they are listed in `.gitignore`). To build:

1. Download the SIAM standard LaTeX macros from SIAM's information for authors
   (<https://epubs.siam.org/journal-authors>, "SIAM Standard LaTeX Macros") and put
   `siamart250211.cls` and `siamplain.bst` in `paper/`.
2. Run `pdflatex` on `supplement`, `main`, `supplement`, `main` (the two files import each
   other's labels with `xr-hyper`), and check that the logs report no undefined references.

Notes on the preamble:

- Theorem-like statements, equations and Algorithm 3.1 are numbered within sections
  (`\numberwithin`), so the statement numbers quoted in code comments and READMEs match the
  paper. The class default would number them consecutively.
- `conjecture` and `remark` are declared with `\newsiamthm` and `\newsiamremark`; theorem,
  lemma, corollary, proposition and proof come from the class.
- The class loads `hyperref`, `xr-hyper`, `algorithm` and `cleveref` itself.
