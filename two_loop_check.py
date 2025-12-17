# two_loop_gap_check.py

import numpy as np

kappa = np.linspace(0, 1, 20)
m0 = 34.78
c1, c2 = 0.12, 0.03

for k in kappa:
    m = m0 * (1 + c1*k + c2*k**2)
    print(k, m)

