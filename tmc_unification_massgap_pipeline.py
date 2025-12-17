import numpy as np
import pandas as pd
import sympy as sp
import os
import matplotlib.pyplot as plt

# =============================
# CONFIG
# =============================
OUT = "out_massgap_all"
os.makedirs(OUT, exist_ok=True)

v = 246.0            # VEV Higgs
lamH = 0.13          # Higgs self-coupling
lamL_list = [0.1, 0.5, 1.0]
L0_list = [0.01, 0.1, 0.5]
kappa_list = [0.0, 0.01, 0.1, 0.5]

# =============================
# POTENTIAL & MASS MATRIX
# =============================
def potential(H, L, lamL, L0, k):
    return (
        k * H**2 * L**2
        + lamH * (H**2 - v**2)**2
        + lamL * (L**2 - L0**2)**2
    )

def mass_matrix(H, L, lamL, L0, k):
    d2V_HH = 12*lamH*H**2 - 4*lamH*v**2 + 2*k*L**2
    d2V_LL = 12*lamL*L**2 - 4*lamL*L0**2 + 2*k*H**2
    d2V_HL = 4*k*H*L
    return np.array([[d2V_HH, d2V_HL],
                     [d2V_HL, d2V_LL]])

# =============================
# STEP A — PARAMETRIC SWEEP
# =============================
rows = []

for lamL in lamL_list:
    for L0 in L0_list:
        for k in kappa_list:
            H = v
            L = L0 if k < 0.2 else L0 / np.sqrt(1 + k)

            M2 = mass_matrix(H, L, lamL, L0, k)
            eigs = np.linalg.eigvals(M2)

            stable = np.all(eigs > 0)
            m1 = np.sqrt(eigs[0]) if stable else np.nan
            m2 = np.sqrt(eigs[1]) if stable else np.nan

            rows.append({
                "lamL": lamL,
                "L0": L0,
                "kappa": k,
                "stable": stable,
                "m1": m1,
                "m2": m2
            })

df = pd.DataFrame(rows)
os.makedirs(f"{OUT}/param_sweep", exist_ok=True)
df.to_csv(f"{OUT}/param_sweep/param_sweep_results.csv", index=False)

# =============================
# STEP B — COLEMAN-WEINBERG 1-LOOP
# =============================
def coleman_weinberg(m2):
    return (m2**2 / (64*np.pi**2)) * (np.log(m2 + 1e-12) - 3/2)

cw_rows = []

for _, r in df.iterrows():
    if r["stable"]:
        V1 = coleman_weinberg(r["m1"]**2) + coleman_weinberg(r["m2"]**2)
        cw_rows.append({**r, "V1_loop": V1})

cw_df = pd.DataFrame(cw_rows)
os.makedirs(f"{OUT}/coleman_weinberg", exist_ok=True)
cw_df.to_csv(f"{OUT}/coleman_weinberg/coleman_weinberg_results.csv", index=False)

# =============================
# STEP C — SYMBOLIC EXPORT
# =============================
H, L, lamL, L0, k, lamH_sym, v_sym = sp.symbols(
    "H L lambda_L L0 kappa lambda_H v", real=True
)

V = (
    k*H**2*L**2
    + lamH_sym*(H**2 - v_sym**2)**2
    + lamL*(L**2 - L0**2)**2
)

M11 = sp.diff(V, H, H)
M22 = sp.diff(V, L, L)
M12 = sp.diff(V, H, L)

M2 = sp.Matrix([[M11, M12], [M12, M22]])
eigvals = M2.eigenvals()

os.makedirs(f"{OUT}/symbolic", exist_ok=True)
with open(f"{OUT}/symbolic/potential.txt", "w") as f:
    f.write(str(V))

with open(f"{OUT}/symbolic/mass_matrix.txt", "w") as f:
    f.write(str(M2))

with open(f"{OUT}/symbolic/eigenvalues.txt", "w") as f:
    f.write(str(eigvals))

# =============================
# PLOT
# =============================
plt.figure()
sub = df[(df["lamL"] == 0.1) & (df["L0"] == 0.1)]
plt.plot(sub["kappa"], sub["m1"], marker="o")
plt.xlabel("kappa")
plt.ylabel("m1")
plt.title("Mass gap vs Higgs–López coupling")
plt.savefig(f"{OUT}/param_sweep/m1_vs_kappa.png")

print("Pipeline finished. Outputs in:", OUT)
