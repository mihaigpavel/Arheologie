"""Running example (Plywood Trust, Kantorovich 1939) and its LP variants.

Reproduces every number in Sections 2.3, 2.4 and 2.6 of the report.
Requires numpy and scipy (>= 1.9 for milp). Run: python variants.py
"""
import itertools
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix

# ---------------------------------------------------------------------------
# Data of the 1939 paper (Kantorovich 1960 translation, Section II, Example 2)
# Productivity a_ik of peeling machine i on material k (units per day).
A = np.array([
    [4.0, 7.0, 8.5, 13.0, 16.5],
    [4.5, 7.8, 9.7, 13.7, 17.5],
    [5.0, 8.0, 10.0, 14.8, 18.0],
    [4.0, 7.0, 9.0, 13.5, 17.0],
    [3.5, 6.5, 8.5, 12.7, 16.0],
    [3.0, 6.0, 8.0, 13.5, 15.0],
    [4.0, 7.0, 9.0, 14.0, 17.0],
    [5.0, 8.0, 10.0, 14.8, 18.0],
])
C = np.array([0.10, 0.12, 0.28, 0.36, 0.14])   # required shares of the output
# Kantorovich's optimal time shares, as printed in the paper
H_K = np.array([
    [0, .3321, 0, 0, .6679],
    [0, .9129, .0871, 0, 0],
    [.5744, 0, .4256, 0, 0],
    [0, 0, .9380, .0620, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [1, 0, 0, 0, 0],
])
n, m = A.shape


def plywood_matrices(A, C):
    """Variables x = (h_11..h_nm, z). Returns c, A_ub, b_ub, A_eq, b_eq."""
    n, m = A.shape
    N = n * m + 1
    obj = np.zeros(N); obj[-1] = -1.0                       # max z
    A_ub = np.zeros((m, N)); b_ub = np.zeros(m)
    for k in range(m):                                      # c_k z - sum_i a_ik h_ik <= 0
        for i in range(n):
            A_ub[k, i * m + k] = -A[i, k]
        A_ub[k, -1] = C[k]
    A_eq = np.zeros((n, N)); b_eq = np.ones(n)
    for i in range(n):                                      # sum_k h_ik = 1
        A_eq[i, i * m:(i + 1) * m] = 1.0
    return obj, A_ub, b_ub, A_eq, b_eq


def solve_plywood(A, C):
    obj, A_ub, b_ub, A_eq, b_eq = plywood_matrices(A, C)
    r = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, method="highs")
    assert r.status == 0
    return -r.fun, r.x[:-1].reshape(A.shape), r


def sets_of(H, A, C):
    """Complete sets produced by a plan H: min_k (output_k / c_k)."""
    return ((A * H).sum(0) / C).min()


def header(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# ---------------------------------------------------------------------------
header("2.3  Running example")
z, H, r = solve_plywood(A, C)
out = (A * H).sum(0)
print(f"optimum z* = {z:.3f}")
print("h_ik (HiGHS):\n", np.round(H, 4))
print("max |h_HiGHS - h_Kantorovich| =", np.abs(H - H_K).max().round(4))
print("output per material:", np.round(out, 3), " required c_k z:", np.round(C * z, 3))
outK = (A * H_K).sum(0)
print("Kantorovich plan: output", np.round(outK, 3), " sets", np.round(outK / C, 3),
      " min =", sets_of(H_K, A, C).round(3))
# multipliers: duals of the output constraints, normalised to sum 1
lam = -r.ineqlin.marginals; lam_n = lam / lam.sum()
mu = -r.eqlin.marginals
print("lambda (raw) =", np.round(lam, 4))
print("lambda (sum=1) =", np.round(lam_n, 4), " lambda/lambda_5 =", np.round(lam / lam[-1], 3))
print("mu_i =", np.round(mu, 3), " sum mu =", mu.sum().round(3))
# rule: machine i works on k only if lambda_k a_ik is maximal
for i in range(n):
    v = lam * A[i]
    best = np.flatnonzero(np.isclose(v, v.max(), rtol=1e-6))
    used = np.flatnonzero(H[i] > 1e-7)
    print(f"machine {i+1}: best parts {best+1}, used {used+1}")
# naive plan: every machine splits its own day in the required proportions
H_s = C / A; H_s = H_s / H_s.sum(1, keepdims=True)
z_s = sets_of(H_s, A, C)
print(f"naive proportional plan: {z_s:.3f} sets, optimum is {100*(z/z_s-1):.1f}% higher")
nverts = sum(1 for _ in itertools.product(range(m), repeat=n))
print("pure assignments (one material per machine):", nverts)

# ---------------------------------------------------------------------------
header("2.4a  Transport")
# Illustrative data (invented): the trust's daily output of 79 sets is made at
# three mills and must reach four furniture factories. Costs in km.
supply = np.array([30, 25, 24])
demand = np.array([20, 15, 25, 19])
cost = np.array([[ 8, 14, 20, 11],
                 [12,  6,  9, 15],
                 [17, 10,  7,  5]], dtype=float)
p, q = cost.shape
Aeq = []; beq = []
for i in range(p):
    row = np.zeros(p * q); row[i * q:(i + 1) * q] = 1; Aeq.append(row); beq.append(supply[i])
for j in range(q):
    row = np.zeros(p * q); row[j::q] = 1; Aeq.append(row); beq.append(demand[j])
T_EQ = np.array(Aeq)
rt = linprog(cost.ravel(), A_eq=T_EQ, b_eq=beq, method="highs-ds")
X = rt.x.reshape(p, q)
print("cost =", rt.fun, " plan:\n", np.round(X, 3))
print("integral:", np.allclose(X, np.round(X)))
u = rt.eqlin.marginals[:p]; v = rt.eqlin.marginals[p:]
red = cost - u[:, None] - v[None, :]
print("potentials u =", u, " v =", v)
print("max |u_i+v_j-c_ij| on used routes =", np.abs(red[X > 1e-9]).max(), "; min reduced cost =", red.min())
# naive: northwest-corner rule
s, d = supply.astype(float).copy(), demand.astype(float).copy(); NW = np.zeros_like(cost); i = j = 0
while i < p and j < q:
    t = min(s[i], d[j]); NW[i, j] = t; s[i] -= t; d[j] -= t
    if s[i] == 0: i += 1
    else: j += 1
print("northwest-corner cost =", (NW * cost).sum())

# ---------------------------------------------------------------------------
header("2.4b  Integer programming: whole shifts")
# Each machine works S shifts per day and each shift goes to a single material.
for S in (1, 2, 3):
    N = n * m + 1
    obj = np.zeros(N); obj[-1] = -1
    rows = []; lo = []; hi = []
    for k in range(m):                       # sum_i a_ik s_ik / S - c_k z >= 0
        row = np.zeros(N); row[[i * m + k for i in range(n)]] = A[:, k] / S; row[-1] = -C[k]
        rows.append(row); lo.append(0); hi.append(np.inf)
    for i in range(n):                       # sum_k s_ik = S
        row = np.zeros(N); row[i * m:(i + 1) * m] = 1; rows.append(row); lo.append(S); hi.append(S)
    integ = np.ones(N); integ[-1] = 0
    rm = milp(obj, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integ,
              bounds=Bounds(np.zeros(N), np.r_[np.full(N - 1, S), np.inf]))
    SH = np.array(rows)
    Si = np.round(rm.x[:-1].reshape(n, m)).astype(int)
    print(f"S={S}: z_int = {-rm.fun:.3f}  ({100*(1+rm.fun/z):.1f}% below LP)  shifts:\n{Si}")
    # rounding the LP solution to the nearest shift pattern
    if S == 3:
        Hr = np.zeros_like(H)
        for i in range(n):
            sh = np.floor(H[i] * S); rest = H[i] * S - sh
            while sh.sum() < S:
                kk = rest.argmax(); sh[kk] += 1; rest[kk] = -1
            Hr[i] = sh / S
        print(f"   rounded LP plan gives {sets_of(Hr, A, C):.3f} sets")

header("2.4b' Cutting stock")
# Illustrative data (invented): 1525 mm wide plywood sheets cut into strips.
W = 1525
w = np.array([700, 450, 320])
dem = np.array([40, 60, 75])
pats = []
for c3 in itertools.product(*[range(W // wi + 1) for wi in w]):
    c3 = np.array(c3)
    if 0 < c3 @ w <= W and all((c3 + np.eye(3, dtype=int)[t]) @ w > W for t in range(3)):
        pats.append(c3)                      # maximal patterns only
P = np.array(pats).T
print("patterns (columns):\n", P, "\nwaste per pattern:", W - w @ P)
lp = linprog(np.ones(P.shape[1]), A_ub=-P, b_ub=-dem, method="highs")
print(f"LP relaxation: {lp.fun:.3f} sheets, x = {np.round(lp.x, 3)}")
ip = milp(np.ones(P.shape[1]), constraints=LinearConstraint(P, dem, np.inf),
          integrality=np.ones(P.shape[1]))
print(f"integer optimum: {ip.fun:.0f} sheets, x = {np.round(ip.x).astype(int)}")
print("round up LP:", np.ceil(lp.x - 1e-9).sum())
print("lower bound ceil(sum w d / W) =", int(np.ceil(w @ dem / W)))
# duals of the LP = prices of strips; pricing knapsack (Gilmore-Gomory)
y = -lp.ineqlin.marginals
print("strip prices y =", np.round(y, 4), " best pattern value =", max(y @ P[:, j] for j in range(P.shape[1])))

# ---------------------------------------------------------------------------
header("2.4c  Two objectives: complete sets vs total veneer")
eps_list = [0, 20, 40, 60, 70, 75, z]
front = []
for eps in eps_list:
    N = n * m
    obj = -A.ravel()                               # max total output sum a_ik h_ik
    A_ub = np.zeros((m, N)); b_ub = -C * eps     # output_k >= c_k eps
    for k in range(m):
        for i in range(n):
            A_ub[k, i * m + k] = -A[i, k]
    A_eq = np.kron(np.eye(n), np.ones(m))
    rr = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(n), method="highs")
    front.append((eps, -rr.fun))
    print(f"sets >= {eps:7.3f}: total veneer {-rr.fun:8.3f}")
print("all machines on their best material:", A.max(1).sum())

# ---------------------------------------------------------------------------
header("2.4d  Uncertain productivities")
rng = np.random.default_rng(1939)
delta = 0.10


def sample(k):
    return A[None] * rng.uniform(1 - delta, 1 + delta, size=(k,) + A.shape)


train = sample(50)
test = sample(10000)
# robust (scenario) LP: max t  s.t.  sum_i a^s_ik h_ik >= c_k t  for all k, s
S_ = len(train); N = n * m + 1
obj = np.zeros(N); obj[-1] = -1
A_ub = np.zeros((S_ * m, N))
for s in range(S_):
    for k in range(m):
        A_ub[s * m + k, [i * m + k for i in range(n)]] = -train[s][:, k]
        A_ub[s * m + k, -1] = C[k]
A_eq = np.zeros((n, N))
for i in range(n):
    A_eq[i, i * m:(i + 1) * m] = 1
rr = linprog(obj, A_ub=A_ub, b_ub=np.zeros(S_ * m), A_eq=A_eq, b_eq=np.ones(n), method="highs")
H_rob = rr.x[:-1].reshape(n, m)
ROB_UB, ROB_EQ = A_ub, A_eq
print(f"robust LP ({S_} scenarios): {S_*m} output constraints, worst-case value on training = {-rr.fun:.3f}")


def evaluate(Hp):
    vals = ((test * Hp[None]).sum(1) / C[None]).min(1)
    return vals.mean(), np.percentile(vals, 5), vals.min()


for name, Hp in [("nominal", H), ("robust", H_rob)]:
    mean, p5, worst = evaluate(Hp)
    print(f"{name:8s}: mean {mean:.2f}  5th pct {p5:.2f}  worst {worst:.2f}")
# perfect information: re-optimise each scenario (first 1000)
zs = np.array([solve_plywood(a, C)[0] for a in test[:1000]])
print(f"re-optimised per scenario (1000): mean {zs.mean():.2f}")
print("nominal plan on unperturbed data:", sets_of(H, A, C).round(3), " robust plan:", sets_of(H_rob, A, C).round(3))
print("robust plan:\n", np.round(H_rob, 3))

# ---------------------------------------------------------------------------
header("2.6  Instance statistics")


def stats(name, Aub, Aeq, nvar, nint=0):
    M = np.vstack([x for x in (Aub, Aeq) if x is not None and len(x)])
    nz = M[M != 0]
    print(f"{name:28s} rows {M.shape[0]:5d}  vars {nvar:5d}  int {nint:4d}  nnz {len(nz):6d}  "
          f"density {len(nz)/M.size:.3f}  |coef| {np.abs(nz).min():g}..{np.abs(nz).max():g}")


_, Aub, _, Aeq, _ = plywood_matrices(A, C)
stats("Plywood (Problem A)", Aub, Aeq, n * m + 1)
stats("Transport", None, T_EQ, p * q)
stats("Whole shifts (S=3)", None, SH, n * m + 1, n * m)
stats("Cutting stock", P, None, P.shape[1], P.shape[1])
stats("Robust plywood (50 scen.)", ROB_UB, ROB_EQ, n * m + 1)

header("extra")
print("nonzero shares: nominal", (H > 1e-6).sum(), " robust", (H_rob > 1e-6).sum())
d = np.round(H, 4) - H_K
for i, k in zip(*np.nonzero(np.abs(d) > 1e-9)):
    print(f"h[{i+1},{k+1}] ours {H[i,k]:.4f} paper {H_K[i,k]:.4f}")
print("per-material range:", [(A[:, k].min(), A[:, k].max(), round(A[:, k].max() / A[:, k].min(), 2)) for k in range(m)])
print("identical machines:", [(i+1, j+1) for i in range(n) for j in range(i+1, n) if np.allclose(A[i], A[j])])
print("rounded-shift plan loss %:", round(100 * (1 - 74.405 / z), 1))
