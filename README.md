# fractional-order-sensitivity

Python code that reproduces all numerical results, tables and figures in Section 7 (Numerical illustration) of the paper

> A. J. Benjamin, K. Yenoke, C. Nicholas, *Differentiability and Stable Identification of the Fractional Orders in a Space–Time Fractional Initial-Boundary Value Problem*, submitted to Zeitschrift für angewandte Mathematik und Physik (ZAMP).

## Requirements

Python 3 with `numpy`, `scipy`, `mpmath` and `matplotlib`:

```bash
pip install numpy scipy mpmath matplotlib
```

## Run order

Run the scripts from this folder in the order below. Later scripts read the data files written by earlier ones.

| Step | Command | What it produces (section numbers refer to the paper) |
|---|---|---|
| 1 | `python3 check1.py` | Validation (i): contour quadrature against the high-precision power series (Subsection 7.1) |
| 2 | `python3 check_large.py` | Validation (ii)–(iii): asymptotic expansion and independence of the contour angle (Subsection 7.1) |
| 3 | `python3 main_fd.py` | Derivative formulas against central finite differences (Subsection 7.2); about 6 min on 2 cores |
| 4 | `python3 analyze.py` | Tables 1 and 2; writes `norms.npy` |
| 5 | `python3 check_sens.py` | Time-domain check of the sensitivity equations, Propositions 5.1 and 5.4 (Subsection 7.3) |
| 6 | `python3 rem45.py` | Data for Figure 3 (logarithmic growth, Remark 4.7) |
| 7 | `python3 profiles.py` | Data for Figure 2 |
| 8 | `python3 figs.py` | `Fig1`, `Fig2`, `Fig3` (PDF and PNG) |
| 9 | `python3 identify.py` | Nondegeneracy (Gram matrix) and Gauss–Newton identification of both orders, Table 3 (Subsection 7.5); about 10 min |
| 10 | `python3 fig_ident.py` | `Fig4` (PDF and PNG) |

`kernels.py`, `series_ref.py`, `ts.py` and `fast.py` are helper modules imported by the scripts above and are not run directly.

## License

MIT License
