"""Project splats to the screen the way the viewer does (EWA)."""
import numpy as np


def xyz(r):
    return np.stack([r['x'], r['y'], r['z']], 1).astype(float)


def cov2d(rows, pos, Rc, f):
    """Project each splat's 3D gaussian to a 2D screen covariance (EWA, like the viewer)."""
    q = np.stack([rows['rot_0'], rows['rot_1'], rows['rot_2'], rows['rot_3']], 1).astype(float)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    sc = np.exp(np.stack([rows['scale_0'], rows['scale_1'], rows['scale_2']], 1).astype(float))
    M = Rc[None] @ R * sc[:, None, :]
    S3 = M @ M.transpose(0, 2, 1)
    pc = (xyz(rows) - pos) @ Rc.T
    z_ = np.where(pc[:, 2] > 0.05, pc[:, 2], 1.0)
    J = np.zeros((len(rows), 2, 3))
    J[:, 0, 0] = f / z_; J[:, 1, 1] = f / z_
    J[:, 0, 2] = -f * pc[:, 0] / z_ ** 2; J[:, 1, 2] = -f * pc[:, 1] / z_ ** 2
    return J @ S3 @ J.transpose(0, 2, 1) + 0.3 * np.eye(2), pc
