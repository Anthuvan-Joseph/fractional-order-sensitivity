Code for Section 6 (Numerical Illustration). Python 3, numpy, scipy, mpmath, matplotlib.
Run order:
  python3 check1.py      # validation: contour vs high-precision series (Subsection 6.1 (i))
  python3 check_large.py # validation (ii)-(iii): asymptotics, contour-angle independence
  python3 main_fd.py     # derivative formulas vs finite differences (about 6 min on 2 cores)
  python3 analyze.py     # Tables 1 and 2, norms.npy
  python3 check_sens.py  # Propositions 5.1/5.2 time-domain check (Subsection 6.3)
  python3 rem45.py       # Remark 4.5 / Figure 3 data
  python3 profiles.py    # Figure 2 data
  python3 figs.py        # Fig1-Fig3 (PDF and PNG)
  python3 identify.py    # Section 7.5: nondegeneracy (Gram matrix) and Gauss-Newton identification (about 10 min)
  python3 fig_ident.py   # Fig4
