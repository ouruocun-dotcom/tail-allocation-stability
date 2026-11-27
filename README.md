# Reproduction code for "Strong reciprocal links control stability in heavy-tailed networks with the same spectral bulk"

Use Python 3.12 or 3.13 with NumPy, SciPy, Matplotlib and ReportLab. We tested the code with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11. Run these commands from the extracted archive:

    python code/reproduce.py all
    python code/supplementary.py
    python redraw_figures.py results --output figures
    python code/stability_window.py
    python code/reciprocal_extension.py

The first command produces Figure 1 and saves the 576 fixed-gain spectra, leading right eigenvectors and per-matrix statistics. The counts in results/scan.json reproduce Table 1 and the disk-test counts. The supplementary command generates Figure S1 and records Tables S1–S3 and S7 in results/supplementary_statistics.json. The plotting command uses the fixed-gain results to draw Figures 2, 3 and S2. On a current laptop, the first three commands take a few minutes in total.

The last two commands reproduce Tables S4–S6. The stability-window command also draws Figure 4. Use its --figures-only option to redraw from results/stability_window.json, or use --summarize-only with the reciprocal-extension command to tabulate results/reciprocal_extension.json. These two commands compute full spectra up to N = 2048 and take much longer than the first three.

The simulations use fixed seeds. Last-digit differences in floating-point eigenvalues can depend on the numerical libraries.
