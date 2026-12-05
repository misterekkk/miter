"""numpy reference for tests/cpp/test_shared_multiclass_exp.cpp (FullHessianSolveMatchesNumpy)."""
import numpy as np


def case(K: int, m: int, lam: float) -> np.ndarray:
    S = np.zeros((K, K))
    G = np.zeros(K)
    for i in range(m):
        z = np.array([0.3 * ((i * 7 + k * 3) % 11) - (1.0 if k == i % K else 0.0) for k in range(K)])
        p = np.exp(z - z.max())
        p /= p.sum()
        w = 0.5 + (i % 4) * 0.25
        e = np.zeros(K)
        e[(i * 5 + 1) % K] = 1.0
        S += w * (np.diag(p) - np.outer(p, p))
        G += w * (p - e)
    return np.linalg.solve(S + lam * np.eye(K), -G)


for K, m, lam in ((3, 7, 3.0), (5, 40, 0.5), (16, 200, 3.0), (16, 5, 1e-3)):
    print(f"// K={K} m={m} lambda={lam}")
    print("{" + ", ".join(f"{v:.17g}" for v in case(K, m, lam)) + "},")
