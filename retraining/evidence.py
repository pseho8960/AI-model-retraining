"""Reference implementation of Stage 91 candidate-conditioned evidence.

Inputs are predictions and leaf IDs from ONE active binary tree ensemble.
No candidate model or operating labels are accepted.
Caller must enforce release dates and membership provenance.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Evidence:
    w: np.ndarray
    boundary: np.ndarray
    F: np.ndarray
    C: np.ndarray
    H: np.ndarray
    v: np.ndarray

    def summary(self):
        f, c, h = (float(a.mean()) for a in (self.F, self.C, self.H))
        return {"w": float(self.w.mean()), "F": f, "C": c, "H": h,
                "U": c*c/(c+h) if c+h else 0.0,
                "boundary": float(self.boundary.mean())}

def membership_weights(old, new):
    """Signed difference of empirical training row weights."""
    old, new = np.asarray(old), np.asarray(new)
    if old.ndim != 1 or new.ndim != 1 or not len(old) or not len(new):
        raise ValueError("Both memberships must be nonempty vectors")
    ids, inv = np.unique(np.concatenate((old, new)), return_inverse=True)
    a = np.bincount(inv[len(old):], minlength=len(ids))/len(new)
    a -= np.bincount(inv[:len(old)], minlength=len(ids))/len(old)
    mask = a != 0
    return ids[mask], a[mask]

def importance_sample(ids, weights, rng, limit=8192):
    """Stage 76 signed importance draw aggregation; exact below limit."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if len(ids) <= limit:
        return ids, weights
    total = np.abs(weights).sum()
    j, count = np.unique(rng.choice(len(ids), limit, replace=True,
                                    p=np.abs(weights)/total), return_counts=True)
    return ids[j], np.sign(weights[j])*total*count/limit

def compute(p_operating, leaf_operating, p_released, y_released,
            leaf_released, signed_weights):
    """Compute v using per-tree leaf sums, then F/C/H on operating rows.

    Released rows align with signed_weights from membership_weights (or
    importance_sample). Leaf IDs need only be unique within each tree.
    Exact for full memberships; sampling approximates v before clipping.
    """
    p = np.asarray(p_operating, dtype=float)
    pr = np.asarray(p_released, dtype=float)
    y = np.asarray(y_released, dtype=float)
    a = np.asarray(signed_weights, dtype=float)
    x, z = np.asarray(leaf_operating), np.asarray(leaf_released)
    if p.ndim != 1 or not len(p) or x.ndim != 2 or z.ndim != 2:
        raise ValueError("Nonempty operating probabilities and 2D leaf arrays required")
    if pr.ndim != 1 or pr.shape != y.shape or pr.shape != a.shape:
        raise ValueError("Released row vectors must align")
    if x.shape[0] != len(p) or z.shape != (len(pr), x.shape[1]) or not x.shape[1]:
        raise ValueError("Leaf shapes must align with probabilities and trees")
    if not all(np.isfinite(t).all() for t in (p,pr,y,a,x,z)):
        raise ValueError("Inputs must be finite")
    if np.any((p<0)|(p>1)) or np.any((pr<0)|(pr>1)) or not np.isin(y,[0,1]).all():
        raise ValueError("Binary labels and probabilities in [0,1] required")
    v = np.zeros(len(p))
    weighted_residual = a*(y-pr)
    for j in range(x.shape[1]):
        ids, inv = np.unique(np.concatenate((z[:,j],x[:,j])), return_inverse=True)
        sums = np.bincount(inv[:len(z)], weights=weighted_residual, minlength=len(ids))
        v += sums[inv[len(z):]]
    v /= x.shape[1]
    w = np.maximum(0., (1-2*(p>.5))*v)
    b = 4*p*(1-p)
    f = w*b
    e = 1-np.maximum(p,1-p)
    return Evidence(w,b,f,f*e,f*(1-e),v)
