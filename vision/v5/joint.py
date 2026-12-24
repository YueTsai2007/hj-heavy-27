"""Subpixel edge measurements frozen in the undistorted image for one window."""
from dataclasses import dataclass
import numpy as np
from .contours import project


@dataclass
class EdgeFactor:
    xyz: np.ndarray
    normals: np.ndarray
    targets: np.ndarray
    slots: list

    def linearize(self, pose, K):
        uv, jac = project(self.xyz, pose, K)
        return ((uv-self.targets)*self.normals).sum(1), np.einsum('ij,ijk->ik',self.normals,jac)


def measure(fit, gray, seed, mask=None, exclude=0):
    valid, _, d, n, p = fit.matches(gray, np.roll(seed,3))
    target = p+d[:,None]*n
    if mask is not None:
        idx = np.rint(target[valid]).astype(int)
        valid[valid] = ~mask[idx[:,1],idx[:,0]].astype(bool)
    slots = [s for s in range(1,7) if s!=exclude and (valid & (fit.ids==s)).sum()>=6]
    use = valid & np.isin(fit.ids, slots)
    if len(slots)<3 or use.sum()<26:
        return None
    return EdgeFactor(fit.xyz[use], n[use], target[use], slots)
