#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tmc_massgap_full_pipeline.py
Ejecuta de forma encadenada:
  A) Barrido paramétrico (mínimos, Hessiano, masas)
  B) Evaluación de corrección 1-loop (Coleman-Weinberg simplificado)
  C) Export simbólico (Lagrangiana, EL, matriz de masas, eigenvals) en LaTeX y txt

Salida: outdir/{param_sweep,coleman_weinberg,symbolic}
Requisitos: numpy, scipy, sympy, pandas, matplotlib
"""
from __future__ import annotations
import os, json, argparse, math, traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from numpy.linalg import eigvals
from scipy.linalg import eigh
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Utilidades ----------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_float(x):
    try:
        return float(np.asarray(x).item())
    except Exception:
        return None

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

# ---------- Modelo (árbol) ----------
def V_tree(H, L, params):
    """Potential tree-level:
       V = lamH*(H^2 - v^2)^2 + lamL*(L^2 - L0^2)^2 + kappa * H^2 * L^2
    """
    lamH = params['lamH']
    v = params['v']
    lamL = params['lamL']
    L0 = params['L0']
    k = params['kappa']
    return lamH * (H*H - v*v)**2 + lamL * (L*L - L0*L0)**2 + k * (H*H)*(L*L)

def grad_V(H, L, params):
    lamH = params['lamH']; v = params['v']; lamL = params['lamL']; L0 = params['L0']; k = params['kappa']
    dVdH = 4.0*lamH*H*(H*H - v*v) + 2.0*k*H*(L*L)
    dVdL = 4.0*lamL*L*(L*L - L0*L0) + 2.0*k*L*(H*H)
    return np.array([dVdH, dVdL], dtype=float)

def hessian_numeric(fun2, x0, eps=1e-6):
    # central finite differences for 2D
    x0 = np.asarray(x0, float)
    n = x0.size
    H = np.zeros((n,n), float)
    f0 = fun2(x0[0], x0[1])
    for i in range(n):
        xp = x0.copy(); xm = x0.copy()
        xp[i] += eps; xm[i] -= eps
        fpp = fun2(xp[0], xp[1]); fmm = fun2(xm[0], xm[1])
        H[i,i] = (fpp - 2.0*f0 + fmm)/(eps*eps)
        for j in range(i+1, n):
            xpp = x0.copy(); xpm = x0.copy(); xmp = x0.copy(); xmm = x0.copy()
            xpp[i]+=eps; xpp[j]+=eps
            xpm[i]+=eps; xpm[j]-=eps
            xmp[i]-=eps; xmp[j]+=eps
            xmm[i]-=eps; xmm[j]-=eps
            fpp = fun2(xpp[0], xpp[1]); fpm = fun2(xpm[0], xpm[1])
            fmp = fun2(xmp[0], xmp[1]); fmm = fun2(xmm[0], xmm[1])
            H[i,j] = (fpp - fpm - fmp + fmm)/(4*eps*eps)
            H[j,i] = H[i,j]
    return H

# ---------- Coleman-Weinberg (1-loop) ----------
def V_1loop_CW(H, L, params, mu=1.0):
    """
    Simplified 1-loop CW potential for two-scalar system:
      V_1loop = (1/64π^2) Σ m_i^4 [ ln(m_i^2/μ^2) - c ]
    where m_i^2 are eigenvalues of Hessian (mass^2), c ~ 3/2 (MS-bar style)
    Returns NaN if any m_i^2 <= 0 (instability / tachyon)
    """
    M = hessian_numeric(lambda hh, ll: V_tree(hh, ll, params), np.array([H,L]), eps=1e-6)
    # eigenvalues of Hessian -> m^2 (in our units)
    try:
        w = np.linalg.eigvals(M)
    except Exception:
        w = np.linalg.eigvals((M+M.T)/2.0)
    w = np.real(w)
    # handle tiny negatives due to numeric error:
    if np.any(w <= 0):
        return np.nan
    c = 1.5
    summ = 0.0
    for m2 in w:
        summ += (m2*m2)*(math.log(m2/(mu*mu)) - c)
    return summ / (64.0 * math.pi**2)

# ---------- Runner: Sweep A (grid or custom) ----------
def run_param_sweep(outdir, params_base, grid):
    """
    grid: dict with keys 'lamL_list', 'L0_list', 'kappa_list'
    returns DataFrame
    """
    outdir = Path(outdir)
    ensure_dir(outdir)
    rows = []
    lamH = params_base['lamH']; v = params_base['v']
    for lamL in grid['lamL_list']:
        for L0 in grid['L0_list']:
            for k in grid['kappa_list']:
                params = dict(lamH=lamH, v=v, lamL=lamL, L0=L0, kappa=k)
                # try minimization with several seeds
                seeds = [np.array([v, L0]), np.array([v*0.8, L0]), np.array([0.1*v, L0]), np.array([v, 0.0]), np.array([0.0, L0])]
                best = None
                for seed in seeds:
                    try:
                        res = minimize(lambda z: V_tree(z[0], z[1], params), x0=seed,
                                       jac=lambda z: grad_V(z[0], z[1], params),
                                       method='BFGS', options={'gtol':1e-8, 'maxiter':2000})
                    except Exception:
                        res = minimize(lambda z: V_tree(z[0], z[1], params), x0=seed, method='Nelder-Mead',
                                       options={'maxiter':5000})
                    if best is None or res.fun < best.fun:
                        best = res
                Hm, Lm = best.x
                Vmin = float(best.fun)
                Hess = hessian_numeric(lambda hh, ll: V_tree(hh, ll, params), np.array([Hm, Lm]), eps=1e-6)
                eigs = np.real(np.linalg.eigvals(Hess))
                eigs_sorted = np.sort(eigs)
                stable = bool(np.all(eigs_sorted > 1e-12))
                m1 = math.sqrt(eigs_sorted[0]) if eigs_sorted[0] > 0 else float('nan')
                m2 = math.sqrt(eigs_sorted[1]) if eigs_sorted[1] > 0 else float('nan')
                rows.append({
                    'lamL': lamL, 'L0': L0, 'kappa': k,
                    'H_min': float(Hm), 'L_min': float(Lm), 'V_min': Vmin,
                    'eig1_m2': float(eigs_sorted[0]), 'eig2_m2': float(eigs_sorted[1]),
                    'stable': bool(stable), 'm1': float(m1), 'm2': float(m2)
                })
                print(f"[SWEEP] lamL={lamL} L0={L0} k={k} -> stable={stable}, m1={m1}, m2={m2}")
    df = pd.DataFrame(rows)
    csvp = outdir / "param_sweep_results.csv"
    df.to_csv(csvp, index=False)
    with open(outdir / "param_sweep_meta.json", "w") as fh:
        json.dump({'base_params': params_base, 'grid': grid}, fh, indent=2, cls=NumpyEncoder)
    print("Saved sweep CSV:", csvp)
    return df

# ---------- Runner: CW evaluations (B) ----------
def run_coleman_weinberg(df_minima, params_base, outdir, mu=None):
    """
    df_minima: DataFrame with minima (as returned by run_param_sweep)
    For each row, evaluate V_1loop and append results.
    """
    outdir = Path(outdir)
    ensure_dir(outdir)
    results = []
    mu = mu or params_base['v']  # default renorm scale ~ v
    for _, row in df_minima.iterrows():
        params = dict(lamH=params_base['lamH'], v=params_base['v'],
                      lamL=float(row['lamL']), L0=float(row['L0']), kappa=float(row['kappa']))
        Hm = float(row['H_min']); Lm = float(row['L_min'])
        V1 = V_1loop_CW(Hm, Lm, params, mu=mu)
        results.append({
            **row.to_dict(),
            'V_1loop': safe_float(V1),
            'V_total_tree_plus_1loop': safe_float((row['V_min'] if 'V_min' in row else V_tree(Hm,Lm,params)) + (V1 if not np.isnan(V1) else 0.0))
        })
        print(f"[CW] point H={Hm:.6g}, L={Lm:.6g} -> V1={V1}")
    df = pd.DataFrame(results)
    outp = outdir / "coleman_weinberg_results.csv"
    df.to_csv(outp, index=False)
    print("Saved CW results:", outp)
    return df

# ---------- Runner: Symbolic exports (C) ----------
def run_symbolic_exports(outdir):
    try:
        import sympy as sp
    except Exception as e:
        print("Sympy not available:", e)
        return None
    outdir = Path(outdir)
    ensure_dir(outdir)
    H, L = sp.symbols('H L', real=True)
    lamH, v, lamL, L0, kappa = sp.symbols('lamH v lamL L0 kappa', real=True)
    V = lamH*(H**2 - v**2)**2 + lamL*(L**2 - L0**2)**2 + kappa*H**2*L**2
    dVdH = sp.diff(V, H)
    dVdL = sp.diff(V, L)
    M = sp.Matrix([[sp.diff(V,H,2), sp.diff(sp.diff(V,H),L)],
                   [sp.diff(sp.diff(V,H),L), sp.diff(V,L,2)]])
    eigs = M.eigenvals()
    # save LaTeX
    with open(outdir/"Lagrangian.tex", "w", encoding="utf-8") as fh:
        fh.write(sp.latex(V))
    with open(outdir/"EL_eqs.tex", "w", encoding="utf-8") as fh:
        fh.write(sp.latex(dVdH) + " \\\\ " + sp.latex(dVdL))
    with open(outdir/"Mass_matrix.tex", "w", encoding="utf-8") as fh:
        fh.write(sp.latex(M))
    with open(outdir/"Mass_matrix_eigs.txt", "w", encoding="utf-8") as fh:
        fh.write("Eigenvalues (symbolic):\n")
        fh.write(str(eigs))
    print("Saved symbolic outputs to", outdir)
    return dict(latex=L, el=[dVdH, dVdL], mass_matrix=M, eigs=eigs)

# ---------- Diagnostics / plotting ----------
def plot_mass_vs_params(df, outpath):
    # quick plot: m1,m2 vs kappa for first lamL,L0 groups
    try:
        import matplotlib.pyplot as plt
        ensure_dir(Path(outpath).parent)
        fig, ax = plt.subplots(1,1, figsize=(6,4))
        # group by lamL,L0, plot m1 vs kappa
        for (lamL, L0), g in df.groupby(['lamL','L0']):
            ax.plot(g['kappa'], g['m1'], marker='o', label=f'lamL={lamL},L0={L0}')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('kappa')
        ax.set_ylabel('m1 (model units)')
        ax.legend(fontsize='small')
        fig.tight_layout()
        fig.savefig(outpath, dpi=150)
        plt.close(fig)
        print("Saved plot:", outpath)
    except Exception as e:
        print("Plotting failed:", e)

# ---------- Main pipeline ----------
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="out_massgap_all")
    p.add_argument("--run_A", action="store_true", help="run param sweep A")
    p.add_argument("--run_B", action="store_true", help="run Coleman-Weinberg B")
    p.add_argument("--run_C", action="store_true", help="run symbolic exports C")
    p.add_argument("--all", action="store_true", help="run A+B+C")
    p.add_argument("--v", type=float, default=246.0)
    p.add_argument("--lamH", type=float, default=0.13)
    p.add_argument("--lamL_list", type=str, default="0.1,0.5,1.0")
    p.add_argument("--L0_list", type=str, default="0.01,0.1,0.5")
    p.add_argument("--kappa_list", type=str, default="0.0,0.01,0.1,0.5")
    p.add_argument("--mu", type=float, default=None, help="scale for CW (default v)")
    args = p.parse_args(argv)

    outroot = Path(args.outdir)
    ensure_dir(outroot)

    # compose grid
    grid = {
        'lamL_list': [float(x) for x in args.lamL_list.split(',') if x.strip()!=''],
        'L0_list'  : [float(x) for x in args.L0_list.split(',') if x.strip()!=''],
        'kappa_list': [float(x) for x in args.kappa_list.split(',') if x.strip()!='']
    }
    params_base = {'lamH': float(args.lamH), 'v': float(args.v), 'mu': args.mu or float(args.v)}

    runA = args.run_A or args.all
    runB = args.run_B or args.all
    runC = args.run_C or args.all
    if not (runA or runB or runC):
        print("No step selected; running all by default.")
        runA = runB = runC = True

    results = {}
    try:
        if runA:
            print("=== STEP A: Parametric sweep ===")
            df = run_param_sweep(outroot/"param_sweep", params_base, grid)
            results['A'] = {'n_points': len(df)}
        else:
            df = pd.read_csv(outroot/"param_sweep"/"param_sweep_results.csv") if (outroot/"param_sweep"/"param_sweep_results.csv").exists() else None

        if runB:
            print("=== STEP B: Coleman-Weinberg 1-loop evaluations ===")
            if df is None:
                raise RuntimeError("No minima table found from A; run A or provide param_sweep CSV.")
            df_cw = run_coleman_weinberg(df, params_base, outroot/"coleman_weinberg", mu=args.mu or params_base['v'])
            results['B'] = {'n_points': len(df_cw)}
        if runC:
            print("=== STEP C: Symbolic exports ===")
            sym = run_symbolic_exports(outroot/"symbolic")
            results['C'] = {'symbolic_generated': bool(sym is not None)}
        # plotting diagnostics
        try:
            if df is not None:
                plot_mass_vs_params(df, outroot/"param_sweep"/"m1_vs_kappa.png")
        except Exception as e:
            print("Plot diagnostics failed:", e)
        # write summary JSON
        with open(outroot/"pipeline_summary.json", "w", encoding="utf-8") as fh:
            summary = {'params_base': params_base, 'grid': grid, 'results': results}
            json.dump(summary, fh, indent=2, cls=NumpyEncoder)
        print("Pipeline finished. Outputs in:", outroot)
    except Exception as e:
        print("Pipeline failed with exception:\n", e)
        traceback.print_exc()

if __name__ == "__main__":
    main()
