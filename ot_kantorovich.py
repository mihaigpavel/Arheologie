import time
import numpy as np
import matplotlib.pyplot as plt
import ot
from scipy.optimize import linprog

def solve_ot_lp(a, b, C):
    m, n = C.shape
    A_rows = np.kron(np.eye(m), np.ones((1, n)))
    A_cols = np.kron(np.ones((1, m)), np.eye(n))
    A_eq = np.vstack([A_rows, A_cols])
    b_eq = np.concatenate([a, b])
    res = linprog(C.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    P = res.x.reshape(m, n)

    u, v = res.eqlin.marginals[:m], res.eqlin.marginals[m:]
    return P, res.fun, u, v

a = np.array([0.30, 0.50, 0.20])
b = np.array([0.25, 0.25, 0.25, 0.25])
xs = np.array([[0, 0], [2, 1], [4, 0]], float)
xt = np.array([[1, 2], [3, 3], [0, 3], [5, 2]], float)
C = ot.dist(xs, xt, metric="euclidean")

P_lp, cost_lp, u, v = solve_ot_lp(a, b, C)
P_emd = ot.emd(a, b, C)
cost_emd = ot.emd2(a, b, C)
P_sk = ot.sinkhorn(a, b, C, reg=0.05)
cost_sk = float((P_sk * C).sum())

np.set_printoptions(precision=3, suppress=True)
print("Cost matrix C (distances):\n", C)
print("\nOptimal plan, SciPy LP:\n", P_lp)
print("\nOptimal plan, POT emd:\n", P_emd)
print(f"\nTotal cost  SciPy LP : {cost_lp:.6f}")
print(f"Total cost  POT emd  : {cost_emd:.6f}")
print(f"Total cost  Sinkhorn : {cost_sk:.6f}  (reg = 0.05)")
print("Same plan (LP vs emd)?", np.allclose(P_lp, P_emd, atol=1e-8))
print("Potentials u (sources):     ", u)
print("Potentials v (destinations):", v)

fig, ax = plt.subplots(figsize=(6, 4.5))
for i in range(len(a)):
    for j in range(len(b)):
        if P_lp[i, j] > 1e-9:
            ax.annotate("", xy=xt[j], xytext=xs[i],
                        arrowprops=dict(arrowstyle="->", lw=1 + 25 * P_lp[i, j], color="#555"))
            mid = (xs[i] + xt[j]) / 2
            ax.text(*mid, f"{P_lp[i, j]:.2f}", fontsize=9, ha="center", va="bottom")
ax.scatter(*xs.T, s=2000 * a, c="#1f77b4", label="bakeries (supply)", zorder=3)
ax.scatter(*xt.T, s=2000 * b, c="#ff7f0e", label="shops (demand)", zorder=3)
ax.set_title(f"Optimal transport plan (total cost {cost_lp:.3f})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, markerscale=0.3, frameon=False)
ax.set_aspect("equal")
ax.margins(0.2)
fig.tight_layout()
fig.savefig("ot_plan.png", dpi=150)
print("\nSaved picture: ot_plan.png")

def timed(f, repeats=5):
    times, out = [], None
    for _ in range(repeats):
        t = time.perf_counter(); out = f(); times.append(time.perf_counter() - t)
    return float(np.median(times)), out

sizes = [10, 25, 50, 100, 200, 400]
REG = 0.01
rng = np.random.default_rng(0)
rows = []
print("\nSciPy LP vs POT on random problems (n sources = n destinations, uniform mass):")
print(f"{'n':>5} {'vars':>8} {'SciPy LP (s)':>13} {'POT emd (s)':>12} {'Sinkhorn (s)':>13}"
      f" {'LP cost gap':>12} {'Sinkhorn gap':>13}")
for n in sizes:
    X, Y = rng.random((n, 2)), rng.random((n, 2))
    an, bn = np.full(n, 1 / n), np.full(n, 1 / n)
    Cn = ot.dist(X, Y, metric="euclidean")
    t_lp, (_, c_lp, _, _) = timed(lambda: solve_ot_lp(an, bn, Cn))
    t_emd, c_emd = timed(lambda: ot.emd2(an, bn, Cn))
    t_sk, P = timed(lambda: ot.sinkhorn(an, bn, Cn, reg=REG))
    c_sk = float((P * Cn).sum())
    gap_lp = abs(c_lp - c_emd) / c_emd
    gap_sk = abs(c_sk - c_emd) / c_emd
    rows.append((n, t_lp, t_emd, t_sk, gap_lp, gap_sk, c_emd, c_sk))
    print(f"{n:>5} {n*n:>8} {t_lp:>13.4f} {t_emd:>12.4f} {t_sk:>13.4f} {gap_lp:>12.1e} {gap_sk:>13.1e}")

R = np.array(rows)
ns = R[:, 0]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

for col, color, name in [(1, BLUE, "SciPy linprog (general LP)"),
                         (2, ORANGE, "POT ot.emd (exact OT)"),
                         (3, AQUA, "POT ot.sinkhorn (approx.)")]:
    ax1.plot(ns, R[:, col], color=color, lw=2, marker="o", ms=5, label=name)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("n (sources = destinations)"); ax1.set_ylabel("solve time (s, log scale)")
ax1.legend(frameon=False, fontsize=9, loc="upper left")
ax1.set_title("(a) Speed", loc="left", color=INK, fontsize=11)
ratio = R[-1, 1] / R[-1, 2]
ax1.annotate(f"SciPy {ratio:.0f}x slower\nthan ot.emd at n = {int(ns[-1])}", xy=(ns[-1], R[-1, 1]),
             xytext=(-12, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)

floor = 1e-16
ax2.plot(ns, np.maximum(R[:, 4], floor), color=BLUE, lw=2, marker="o", ms=5,
         label="SciPy linprog")
ax2.plot(ns, R[:, 5], color=AQUA, lw=2, marker="o", ms=5, label=f"POT ot.sinkhorn (reg = {REG})")
ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(1e-17, 1)
ax2.text(ns[0], 1e-15, "SciPy linprog: same answer as ot.emd\n(difference = rounding error, ~1e-16)",
         color=INK, fontsize=9, va="bottom")
ax2.text(ns[0], 2e-3, f"POT ot.sinkhorn (reg = {REG}): {100*R[:,5].min():.1f}-{100*R[:,5].max():.1f}% off",
         color=INK, fontsize=9, va="top")
ax2.set_xlabel("n (sources = destinations)")
ax2.set_ylabel("relative cost difference vs ot.emd (log)")
ax2.set_title("(b) Accuracy", loc="left", color=INK, fontsize=11)

for ax in (ax1, ax2):
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes]); ax.minorticks_off()
    for s in ax.spines.values(): s.set_color(GRID)
fig.tight_layout()
fig.savefig("ot_comparison.png", dpi=200)
print("\nSaved picture: ot_comparison.png")

lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{time (ms)} & \multicolumn{2}{c}{$W_1$} & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         r"$n$ & \texttt{linprog} & \texttt{ot.emd} & Sinkhorn & exact & Sinkhorn & error \\",
         r"\midrule"]
for n, t_lp, t_emd, t_sk, g_lp, g_sk, w, w_sk in rows:
    lines.append(f"{int(n)} & {1e3*t_lp:.1f} & {1e3*t_emd:.2f} & {1e3*t_sk:.1f} & "
                 f"{w:.3f} & {w_sk:.3f} & {100*g_sk:.1f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open("ot_table.tex", "w").write("\n".join(lines) + "\n")
print("Saved LaTeX table: ot_table.tex")
