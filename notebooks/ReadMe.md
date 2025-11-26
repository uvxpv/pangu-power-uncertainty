## Requirements for plotting notebooks

The plotting notebooks use:

- Matplotlib
- The PGF backend for LaTeX-quality fonts in figures

To export `.pgf` figures, you need a LaTeX installation
available on the PATH. On the cluster I used [TinyTeX](https://yihui.org/tinytex/).

If LaTeX is missing, you can still run the notebooks, but PGF export cells
will raise an error.
