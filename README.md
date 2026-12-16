<div align="center">

# Linear Programming: from Kantorovich to GPUs

### An end-to-end tutorial that follows **one** problem from a 1939 plywood factory in Leningrad to the GPU solvers of today

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](LinearProgramming_ArheologiaMasinilorInteligente1.pdf)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![Solver](https://img.shields.io/badge/solver-HiGHS-1f77b4.svg)](https://highs.dev/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

*Archaeology of Intelligent Machines, 2026 · University of Bucharest*

</div>

---

> In 1939 Leonid Kantorovich was asked by the Laboratory of the Plywood Trust in Leningrad
> how to split the working day of eight veneer-peeling machines across five kinds of wood.
> He invented **linear programming** to answer it, and called his dual prices *resolving multipliers*.
> Eighty-seven years later, every solver we ran — simplex, interior point, first-order — still returns them.

This repository is the code behind our report. Instead of surveying LP methods one by one, we take
**a single problem** — Kantorovich's plywood trust — and carry it along the whole path: the real
situation, the model, the Python code, the optimal plan, its dual prices, the main LP variants,
optimal transport, and a timing comparison of five modern Python libraries.

## Highlights

| | |
|---|---|
| **Reproduced** | Kantorovich's 1939 plan agrees with HiGHS **to four decimals** (4 of 40 entries differ by 0.0001, from his rounding) |
| **Optimum** | `z* = 78.718` complete sets/day, **4.8 % above** the naive proportional plan — matching his reported ~5 % |
| **Duality** | The dual values of the output constraints *are* his resolving multipliers: `λ = (2.121, 1.319, 1.060, 0.707, 0.559)`, with `Σ μᵢ = 78.718` |
| **Variants** | Transport, integer whole shifts, cutting stock, multi-objective, robust LP under ±10 % uncertainty |
| **Optimal transport** | The same LP that moves plywood also computes the Wasserstein distance — exact LP vs. `ot.emd` vs. Sinkhorn |
| **Benchmark** | 5 libraries × 9 instances up to 2,001 variables: **all find the same optimum**, CVXPY is ~47× slower than the fastest |

## Repository map

| File | What it is |
|---|---|
| [`LinearProgramming_ArheologiaMasinilorInteligente1.pdf`](LinearProgramming_ArheologiaMasinilorInteligente1.pdf) | The full report |
| [`variants.py`](variants.py) | Every number in Sections 2.3, 2.4 and 2.6: the running example, duals, and the four LP variants |
| [`lp_5_libraries.ipynb`](lp_5_libraries.ipynb) | The timing experiment — SciPy, PuLP, Pyomo, CVXPY, OR-Tools on 4 historical + 5 synthetic instances |
| [`ot_kantorovich.py`](ot_kantorovich.py) | Optimal transport: LP duals as potentials, exact vs. Sinkhorn, scaling to n = 400 |
| `scalabilitate.png`, `build_vs_solve.png` | Figures produced by the notebook |

## Quickstart

New to linear programming, or to Python environments? Start with the
[tutorial](#tutorial-solve-your-first-linear-program) below.

```bash
git clone https://github.com/mihaigpavel/Arheologie.git
cd Arheologie
pip install numpy scipy matplotlib pot

python variants.py          # the running example + all LP variants
python ot_kantorovich.py    # optimal transport (writes ot_plan.png, ot_comparison.png)
```

For the library comparison, open `lp_5_libraries.ipynb` (in Jupyter or Colab) — its first cell
installs everything it needs, including PuLP, Pyomo, CVXPY and OR-Tools.

Tested with Python 3.15.2, NumPy 2.5 and SciPy 1.18, whose `linprog` and `milp` call **HiGHS**.

## Tutorial: solve your first linear program

No LP background needed, only basic Python. You will solve the first example of Kantorovich's 1939
paper, a smaller sibling of the plywood problem, then read the answer and change it yourself.

### 1. Set up Python

From the `Arheologie` folder, create a virtual environment so the packages stay out of your system
Python (recent Ubuntu and Debian versions refuse a plain `pip install` outside one):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install numpy scipy matplotlib pot "pulp<4"
```

Activate it again each time you open a new terminal, and do not commit the `.venv` folder.

### 2. Turn the question into a model

A workshop makes an object from **two parts, one of each**. Three groups of machines can make either
part, at these rates per day:

| Machine group | Part 1 | Part 2 |
|---|---:|---:|
| 3 milling machines | 30 | 60 |
| 3 turret lathes | 60 | 90 |
| 1 automatic lathe | 30 | 80 |

How should each group split its day to finish the most complete objects? Every LP needs the same
three ingredients:

| Ingredient | Question to ask | Here |
|---|---|---|
| **Variables** | What do I get to decide? | `hᵢₖ`, the share of the day group *i* spends on part *k*, and `z`, the number of complete objects |
| **Objective** | What do I want more (or less) of? | maximise `z` |
| **Constraints** | What limits me? | at least `z` of each part; each group's shares add up to 1; nothing is negative |

It is a *linear* program because variables are only multiplied by constants and added together,
never multiplied by each other.

### 3. Write it in Python

`linprog` expects the model in one fixed form: **minimise** `c·x`, subject to `A_ub·x ≤ b_ub` and
`A_eq·x = b_eq`. Two rewrites get us there: maximising `z` becomes minimising `−z`, and
`output ≥ z` becomes `z − output ≤ 0`. Save this as `first_lp.py`:

```python
import numpy as np
from scipy.optimize import linprog

# Parts per day for each machine group (rows) and part type (columns)
A = np.array([[30, 60],    # 3 milling machines
              [60, 90],    # 3 turret lathes
              [30, 80]])   # 1 automatic lathe
n, m = A.shape

# Variables, in this order: h11, h12, h21, h22, h31, h32, z
c = np.zeros(n * m + 1)
c[-1] = -1                              # linprog minimises, so max z = min -z

# Output: z - sum_i a_ik h_ik <= 0, one row per part
A_ub = np.zeros((m, n * m + 1))
for k in range(m):
    for i in range(n):
        A_ub[k, i * m + k] = -A[i, k]
    A_ub[k, -1] = 1
b_ub = np.zeros(m)

# Time: sum_k h_ik = 1, one row per machine group
A_eq = np.zeros((n, n * m + 1))
for i in range(n):
    A_eq[i, i * m:(i + 1) * m] = 1
b_eq = np.ones(n)

res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
              bounds=(0, None), method="highs")

print("status:", res.status, "-", res.message)
print("complete sets per day:", round(-res.fun, 3))
print("plan (share of the day):\n", res.x[:-1].reshape(n, m).round(4))
print("output per part:", (A * res.x[:-1].reshape(n, m)).sum(0).round(3))
print("multipliers:", -res.ineqlin.marginals.round(4))
```

### 4. Run it and read the answer

```console
$ python first_lp.py
status: 0 - Optimization terminated successfully. (HiGHS Status 7: Optimal)
complete sets per day: 86.667
plan (share of the day):
 [[0.8889 0.1111]
 [1.     0.    ]
 [0.     1.    ]]
output per part: [86.667 86.667]
multipliers: [0.6667 0.3333]
```

- **Status first.** `0` means optimal. With any other status, do not trust the rest.
- **The plan.** Turret lathes make only part 1, the automatic lathe only part 2, and the milling
  machines split their day 89 % / 11 % to balance the two. If every group simply split its day in
  half, we would finish 60 objects instead of 86.7.
- **The multipliers** (dual values) say what one extra part is worth: a spare part 1 adds 0.667
  objects, a spare part 2 only 0.333. They also explain the plan. A turret lathe earns
  `0.667 × 60 = 40` on part 1 and `0.333 × 90 = 30` on part 2, so it makes part 1. The milling
  machines earn 20 on either, which is why they are the ones that split.

### 5. Change something

1. **Buy a second automatic lathe:** change its row to `[60, 160]`. You should get `109.091`
   objects, and the milling machines stop splitting their day.
2. **Solve the plywood problem:** replace `A` with the 8 × 5 table [below](#the-running-example),
   add `C = np.array([0.10, 0.12, 0.28, 0.36, 0.14])`, and change `A_ub[k, -1] = 1` to
   `A_ub[k, -1] = C[k]`. You should get `78.718` and the multipliers of the report.

### 6. The same model without matrices

Filling matrices by hand is good for learning, but modelling libraries let you write the constraints
almost as on paper. With PuLP (`first_lp_pulp.py`):

```python
import pulp

A = [[30, 60], [60, 90], [30, 80]]
machines, parts = range(3), range(2)

prob = pulp.LpProblem("machine_tools", pulp.LpMaximize)
h = pulp.LpVariable.dicts("h", (machines, parts), lowBound=0)
z = pulp.LpVariable("z", lowBound=0)

prob += z                                                         # objective
for k in parts:
    prob += pulp.lpSum(A[i][k] * h[i][k] for i in machines) >= z  # output
for i in machines:
    prob += pulp.lpSum(h[i][k] for k in parts) == 1               # time

prob.solve(pulp.PULP_CBC_CMD(msg=False))
print(pulp.LpStatus[prob.status], round(z.value(), 3))
for i in machines:
    print([round(h[i][k].value(), 4) for k in parts])
```

It prints the same 86.667 and the same plan. To require whole numbers, add `cat="Integer"` to a
variable: the problem becomes an *integer* program, which can be much harder to solve.

### 7. Run the code of the report

With the same environment active:

| Command | What you get |
|---|---|
| `python variants.py` | The plywood problem and all its variants, printed section by section (a few seconds) |
| `python ot_kantorovich.py` | Optimal transport, two figures and a LaTeX table (about half a minute); a Sinkhorn convergence warning is expected |
| `pip install notebook`, then `jupyter notebook lp_5_libraries.ipynb` | The five-library comparison; choose *Run All*. It overwrites the two `.png` figures with your own timings |

### When it does not work

| Symptom | Likely cause |
|---|---|
| `externally-managed-environment` | The virtual environment is not active; repeat the `activate` line |
| `ModuleNotFoundError: No module named 'ot'` | The package is called `pot`, not `ot`: `pip install pot` |
| Status `2`, infeasible | The constraints contradict each other; remove them one at a time to find the culprit |
| Status `3`, unbounded | A limit is missing, or a sign is flipped in `c` or `A_ub` |
| The optimum is 0 or negative | You forgot that `linprog` minimises: use `-1` in `c` and read `-res.fun` |

## The running example

Eight machines, five materials. `aᵢₖ` is what machine *i* produces per day if it works only on
material *k*; the trust needs the five materials in the fixed shares `cₖ`.

| Machine *i* | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 4.0 | 7.0 | 8.5 | 13.0 | 16.5 |
| 2 | 4.5 | 7.8 | 9.7 | 13.7 | 17.5 |
| 3 | 5.0 | 8.0 | 10.0 | 14.8 | 18.0 |
| 4 | 4.0 | 7.0 | 9.0 | 13.5 | 17.0 |
| 5 | 3.5 | 6.5 | 8.5 | 12.7 | 16.0 |
| 6 | 3.0 | 6.0 | 8.0 | 13.5 | 15.0 |
| 7 | 4.0 | 7.0 | 9.0 | 14.0 | 17.0 |
| 8 | 5.0 | 8.0 | 10.0 | 14.8 | 18.0 |
| **share `cₖ`** | 0.10 | 0.12 | 0.28 | 0.36 | 0.14 |
| **`λₖ` (ours)** | **2.121** | **1.319** | **1.060** | **0.707** | **0.559** |

With `hᵢₖ ≥ 0` the share of the day machine *i* spends on material *k*, and `z` the number of
complete sets:

```
max  z
s.t. Σᵢ aᵢₖ hᵢₖ  ≥  cₖ z     for every material k
     Σₖ hᵢₖ      =  1        for every machine i
     hᵢₖ ≥ 0
```

41 variables, 13 constraints. Kantorovich estimated **about a billion** corner solutions and
refused to enumerate them; HiGHS solves it in milliseconds. Only 12 of the 40 shares are nonzero:
four machines work on a single material, four split their day between two.

**Reading the multipliers.** Machine 6 earns `0.707 × 13.5 = 9.54` on material 4 and at most
`1.060 × 8.0 = 8.48` anywhere else — so it works only on material 4. That is Kantorovich's rule,
word for word, and it holds for all eight machines. The multipliers are also shadow prices: one
extra unit of material 1 bought from outside would buy 2.12 more sets, one of material 5 only 0.56.
**Material 1 is the bottleneck**, because every machine is slowest on it.

## What happens when you change the question

| Variant | Result |
|---|---|
| **Transport** (3 mills → 4 factories) | Cost **600** vs. 640 for the northwest-corner rule; the solution is integral for free, and the duals are potentials `uᵢ + vⱼ = cᵢⱼ` |
| **Whole shifts** (integer) | `S = 3` → 77.222 sets (−1.9 %). **Rounding the LP plan gives 74.405 (−5.5 %)** — rounding breaks the balance between materials |
| **Cutting stock** | LP relaxation 54.44 sheets, integer optimum 55, area bound 52. The LP duals `(4/9, 1/3, 2/9)` are exactly Gilmore–Gomory's pattern prices |
| **Two objectives** | Pareto front from 135.0 units of veneer / 0 sets to 78.7 / 78.7 sets; each extra set costs 0.67–0.78 units of total output |
| **Uncertain data** (±10 %) | The optimal plan is fragile — all five constraints are tight, mean drops to 74.61. A 50-scenario robust LP gives up 1.7 nominal sets but wins on average (75.04) and at the 5th percentile (72.60) |

## From plywood to Wasserstein

Kantorovich's 1942 note on the *translocation of masses* is the same LP. When `cᵢⱼ` is a distance,
its optimum is the Wasserstein distance `W₁` — the one behind Wasserstein GANs. We compare an
exact general-purpose LP, a specialised network solver, and the entropic Sinkhorn approximation:

| *n* | `linprog` (ms) | `ot.emd` (ms) | Sinkhorn (ms) | exact `W₁` | Sinkhorn | error |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.8 | 0.07 | 7.6 | 0.212 | 0.214 | 0.8 % |
| 50 | 10.1 | 0.18 | 8.9 | 0.126 | 0.129 | 2.7 % |
| 100 | 60.1 | 0.50 | 10.7 | 0.116 | 0.121 | 3.7 % |
| 200 | 366.5 | 1.54 | 20.4 | 0.058 | 0.063 | 7.5 % |
| 400 | **3469.6** | **8.06** | 112.1 | 0.066 | 0.072 | 8.4 % |

Both exact solvers agree to ~1e-16 — it really is an ordinary LP. But at n = 400 (160,000
variables) the generic `linprog` is **430× slower** than `ot.emd`, which exploits the network
structure. Sinkhorn trades 0.8–8.4 % accuracy for speed; on a CPU at these sizes it still loses to
`ot.emd`, so its advantage only shows up on larger problems, on GPUs, or when gradients are needed.

## Five libraries, one problem

Same model written five times, solved on instances from 51 to 2,001 variables.
**All five agree on the optimum to six digits** — what differs is everything around the solver.

<div align="center">
<img src="scalabilitate.png" width="49%" alt="Running time vs. problem size">
<img src="build_vs_solve.png" width="43%" alt="Build vs. solve time at 80x25">
</div>

Total time (ms) on the largest instance, 80 machines × 25 materials, 2,001 variables:

| Library | Build | Solve | **Total** |
|---|---:|---:|---:|
| SciPy (HiGHS) | 19.6 | 37.3 | **56.9** |
| OR-Tools (GLOP) | 45.7 | 17.8 | **63.5** |
| Pyomo (HiGHS) | 18.4 | 80.7 | **99.1** |
| PuLP (CBC) | 88.6 | 84.8 | **173.4** |
| CVXPY (Clarabel) | 243.2 | 2415.8 | **2658.9** |

The lesson: **the library is not the solver.** Most of the spread comes from the modelling layer
and the default solver behind it — Pyomo and SciPy call the same HiGHS and still differ. On small
instances, building the model takes longer than solving it.

## A short history, in the code

| Year | Method | Worst case |
|---|---|---|
| 1939 | Resolving multipliers (Kantorovich) | — |
| 1947 | Simplex (Dantzig) | exponential |
| 1972 | Klee–Minty cube | shows the above |
| 1979 | Ellipsoid (Khachiyan) | polynomial |
| 1984 | Interior point (Karmarkar) | polynomial |
| 2004 | Smoothed analysis (Spielman–Teng) | explains simplex |
| 2021 | PDLP (first-order) | — |
| 2023 | cuPDLP (PDLP on GPU) | — |

Simplex is exponential in the worst case and used everywhere; the ellipsoid method is polynomial
and used nowhere. First-order methods turned LP into matrix-vector products, which is why it
suddenly moved to the GPU — HiGHS shipped its own PDLP solver for NVIDIA GPUs in version 1.14.

## Limitations

Our instances are tiny — the largest has 258 constraints, while the methods we describe were built
for millions. We ran nothing on a GPU: everything about PDLP and cuPDLP comes from the literature.
The data is partly historical (copied from the 1939 translation) and partly invented, and we say so
each time. The library timings are single runs on one machine with each library's default solver,
so they mix the modelling layer with the solver and are **not** a benchmark in the sense of
Dolan & Moré (2002).

## Authors

University of Bucharest · `{valentin-nicolae.danciu, matei.petruc, mihai-george.pavel, vlad-gabriel.apostol}@s.unibuc.ro`

| Author | Contribution |
|---|---|
| **Valentin-Nicolae Danciu** | History of LP methods (simplex, interior point, first-order), duality |
| **Matei Petruc** | Reproduction of the 1939 numerical examples, the LP variants, the data section (`variants.py`) |
| **Mihai-George Pavel** | The repository and the five-library timing experiment |
| **Vlad Gabriel Apostol** | Optimal transport, from the transport of masses to the Wasserstein distance (`ot_kantorovich.py`) |

## Key references

- L. V. Kantorovich (1960). *Mathematical methods of organizing and planning production.* **Management Science** 6(4):366–422. [English translation of the 1939 original]
- L. V. Kantorovich (1942). *On the translocation of masses.* Doklady Akademii Nauk SSSR 37(7–8).
- G. B. Dantzig (1963). *Linear Programming and Extensions.* Princeton University Press.
- N. Karmarkar (1984). *A new polynomial-time algorithm for linear programming.* Combinatorica 4(4).
- Q. Huangfu & J. A. J. Hall (2018). *Parallelizing the dual revised simplex method.* Math. Prog. Comp. 10(1). [HiGHS]
- D. Applegate et al. (2021). *Practical large-scale linear programming using primal-dual hybrid gradient.* NeurIPS 34. [PDLP]
- H. Lu & J. Yang (2023). *cuPDLP.jl: a GPU implementation of restarted PDHG for linear programming.* arXiv:2311.12180.
- M. Cuturi (2013). *Sinkhorn distances: lightspeed computation of optimal transport.* NeurIPS 26.

The full bibliography is in the [report](LinearProgramming_ArheologiaMasinilorInteligente1.pdf).

## License

[MIT](LICENSE). The data from the 1939 paper is reproduced from the 1960 English translation for
educational purposes.
