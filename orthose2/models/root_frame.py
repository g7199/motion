"""The root frame of the HumanML3D features, as the dataset builds them
(motion_process.recover_root_rot_pos / recover_from_ric):

  heading     H[t] = 2 * sum_{u<t} rot_vel[u]     (channel 0 is half the yaw step:
                                                   the y of the root quaternion's step)
  root path   p[t] = p[t-1] + R(H[t]) v[t-1]      (channels 1:3, the step to the next
                                                   frame in the next frame's facing)
  positions   ric[t] = R(-H[t]) (J[t] - p[t])     (channels 4:67, joints 1..21)
  velocities  vel[t] = R(-H[t]) (J[t+1] - J[t])   (channels 193:259, all 22 joints)

with R(a) (x, z) = (x cos a - z sin a, x sin a + z cos a); a heading H faces
(-sin H, cos H). The last frame's root step and joint velocities point past
the clip and are kept as they are."""
import numpy as np


def rotate(a, x, z):
    c, s = np.cos(a), np.sin(a)
    return x * c - z * s, x * s + z * c


def heading(rot_vel):
    rv = np.asarray(rot_vel, np.float64)
    H = np.zeros(len(rv))
    H[1:] = 2.0 * np.cumsum(rv[:-1])
    return H


def path(rot_vel, vx, vz):
    """Root channels -> (x, z, H)."""
    H = heading(rot_vel)
    dx, dz = rotate(H[1:], np.asarray(vx, np.float64)[:-1], np.asarray(vz, np.float64)[:-1])
    x = np.concatenate([[0.0], np.cumsum(dx)])
    z = np.concatenate([[0.0], np.cumsum(dz)])
    return x, z, H


def channels(x, z, H, last):
    """Inverse of path: a world path and heading -> (rot_vel, vx, vz); `last`
    = the (rot_vel, vx, vz) kept at the final frame."""
    x, z, H = (np.asarray(a, np.float64) for a in (x, z, H))
    rv = np.append(0.5 * np.diff(H), last[0])
    vx, vz = rotate(-H[1:], np.diff(x), np.diff(z))
    return rv, np.append(vx, last[1]), np.append(vz, last[2])


def offset(x, z, H, xr, zr, Hr):
    """A root path (xr, zr, Hr) as its offset from a reference path (x, z, H), frame by frame in the reference's own
    frame: (T,3) = (x, z, heading)."""
    H = np.asarray(H, np.float64)
    ox, oz = rotate(-H, np.asarray(xr, np.float64) - x, np.asarray(zr, np.float64) - z)
    return np.stack([ox, oz, np.asarray(Hr, np.float64) - H], -1)


def apply_offset(x, z, H, o):
    """Inverse of offset: the reference path (x, z, H) moved by a per-frame offset o (T,3) given in its frame."""
    o = np.asarray(o, np.float64)
    dx, dz = rotate(np.asarray(H, np.float64), o[:, 0], o[:, 1])
    return x + dx, z + dz, H + o[:, 2]
