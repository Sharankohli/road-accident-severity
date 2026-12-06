# Final report (LaTeX)

`main.tex` is the final report. Figures are read from `../figures/`.

Compile from this folder (two passes for references):

```
pdflatex main.tex
pdflatex main.tex
```

or upload `main.tex` and the `report/figures/` folder to Overleaf (keep the `figures` folder one level above `main.tex`, or change `\graphicspath`). The compiled PDF goes to `report/Report_Group_XX.pdf`.

Section owners: data and M3 (Sharan), features and leakage (Xinyu), ensembles and final test (Song), CatBoost check, interpretation and recommendations (Fotsing). The M2 and M4a text was assembled by Sharan from the merged results and is to be checked by its owners.
