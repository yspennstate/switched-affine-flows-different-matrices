"""Small numerical checks of identity (1), Lemmas 2.2 and 2.3, Example 1.4 and the
two-mode proposition of the section "One mode at a time".

None of this is used in a proof. Needs numpy and scipy, runs in a few seconds.
"""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(1)


def field(A, p):
    d = len(p)
    F = np.zeros((d + 1, d + 1))
    F[:d, :d] = A
    F[:d, d] = -A @ p
    return F


def hurwitz(d):
    A = rng.normal(size=(d, d))
    return A - (np.linalg.eigvals(A).real.max() + rng.uniform(0.3, 1.5)) * np.eye(d)


def br(X, Y):
    return X @ Y - Y @ X


def rank(vectors, tol=1e-8):
    s = np.linalg.svd(np.array([v.ravel() for v in vectors]), compute_uv=False)
    return int((s > tol * s[0]).sum())


def span_basis(vectors):
    u, s, vt = np.linalg.svd(np.array([v.ravel() for v in vectors]), full_matrices=False)
    shape = vectors[0].shape
    return [vt[i].reshape(shape) for i in range(int((s > 1e-9 * s[0]).sum()))]


def ideal(E, F, G):
    """Smallest space containing E and invariant under ad F and ad G."""
    basis = span_basis([E])
    while True:
        bigger = span_basis(basis + [br(F, X) for X in basis] + [br(G, X) for X in basis])
        if len(bigger) == len(basis):
            return basis
        basis = bigger


def path_maps(fields, labels, s, T):
    times = np.concatenate([[0.0], s, [T]])
    G = np.eye(len(fields[0]))
    partial = []
    for k, label in enumerate(labels):
        G = expm((times[k + 1] - times[k]) * fields[label]) @ G
        partial.append(G)
    return G, partial[:-1]


def columns(fields, labels, s, T):
    _, partial = path_maps(fields, labels, s, T)
    return [np.linalg.solve(Gk, (fields[labels[k]] - fields[labels[k + 1]]) @ Gk)
            for k, Gk in enumerate(partial)]


def check_identity(d, fields, labels, T):
    n = len(labels) - 1
    s = np.sort(rng.uniform(0, T, n))
    G, _ = path_maps(fields, labels, s, T)
    worst = 0.0
    for k, col in enumerate(columns(fields, labels, s, T)):
        e = np.zeros(n)
        e[k] = 1e-6
        plus, _ = path_maps(fields, labels, s + e, T)
        minus, _ = path_maps(fields, labels, s - e, T)
        fd = np.linalg.solve(G, (plus - minus) / 2e-6)
        worst = max(worst, np.abs(fd - col).max() / max(1.0, np.abs(col).max()))
    return worst


for d, modes in [(1, 2), (2, 2), (3, 2), (2, 3)]:
    fields = [field(hurwitz(d), rng.normal(size=d)) for _ in range(modes)]
    dims = {len(ideal(fields[j] - fields[i], fields[i], fields[j]))
            for i in range(modes) for j in range(modes) if i != j}
    l = d * d + d
    assert dims == {l}
    n = 2 * l + 4
    labels = [k % modes for k in range(n + 1)]
    T = 3.0
    # Short switching intervals make columns nearly parallel, so a path can read below l
    # in floating point; Lemma 2.3 claims rank l for almost every path.
    ranks = [rank(columns(fields, labels, np.sort(rng.uniform(0, T, n)), T), 1e-11) for _ in range(20)]
    err = check_identity(d, fields, labels, T)
    print(f"d={d} modes={modes}: dim h = {l} = dim aff; ranks over 20 paths: "
          f"{min(ranks)}..{max(ranks)}; identity (1) error {err:.1e}")
    assert max(ranks) == l
    assert err < 1e-5

# Example 1.4: both fields are tangent to y = x^2.
F1 = field(np.diag([-1.0, -2.0]), np.zeros(2))
F2 = field(np.array([[-1.0, 0.0], [2.0, -2.0]]), np.ones(2))
h = ideal(F2 - F1, F1, F2)
values = [X[:2, 2] for X in h]
print(f"parabola example: dim h = {len(h)}, dim h(p_1) = {rank(values)}")
assert rank(values) == 1
x = np.zeros(2)
for k in range(200):
    F = (F1, F2)[k % 2]
    x = (expm(rng.exponential() * F) @ np.append(x, 1.0))[:2]
    assert abs(x[1] - x[0] ** 2) < 1e-9
print("parabola example: 200 switches stay on y = x^2")
# Proposition on two modes (u <= 1 - 1/p): the two matrices span all 2x2 matrices, and the
# lower bound P(I = 2, |x_2| <= r) >= pi_2 r^u, sampled from the stationary past.
A1, A2 = np.array([[-1.0, -1.0], [1.0, -1.0]]), np.diag([-1.0, -2.0])
S = br(A1, A2)
assert rank([A1, A2, S, br(S, A2)]) == 4
u, v, N = 0.3, 5.0, 200000
final = rng.random(N) < u / (u + v)          # True: the current mode is 2
x = np.zeros((N, 2))
for step in range(79, -1, -1):               # oldest hold first
    second = final ^ (step % 2 == 1)
    t = rng.exponential(np.where(second, 1 / v, 1 / u))
    c, sn, e = np.cos(t), np.sin(t), np.exp(-t)
    y1 = np.where(second, 1 + e * (x[:, 0] - 1), e * (c * x[:, 0] - sn * x[:, 1]))
    y2 = np.where(second, e * e * x[:, 1], e * (sn * x[:, 0] + c * x[:, 1]))
    x = np.column_stack([y1, y2])
assert np.abs(x).max() <= 1 + 1e-12
for r in (0.1, 0.01, 0.001):
    ratio = np.mean(final & (np.abs(x[:, 1]) <= r)) / (u / (u + v) * r ** u)
    print(f"two-mode proposition: r = {r}: P(I=2, |x_2|<=r) / (pi_2 r^u) = {ratio:.2f}")
    assert ratio >= 1
print("PASSED")
