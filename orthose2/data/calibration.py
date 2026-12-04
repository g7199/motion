"""The calibration pose at the start of HumanML3D clips.

AMASS recordings often begin with the actor in the calibration pose -- a T- or A-pose, both arms held out to the sides
with straight elbows -- lowering the arms before the activity. HumanML3D trims fixed durations from a few subsets only,
so the pose stays at the start of ~3% of its clips, and a model trained on them starts motions in that pose for texts
that have nothing to do with it.

The cuts are a reviewed list, calibration_cuts.json: {clip: {"cut": the first frame kept, "caption": the index of the
caption training reads}} for the train and val originals; a mirrored clip ("M<clip>") takes its original's entry.
calibration_frames below proposed the candidates; every candidate and every near miss was then checked by eye
(2026-11-14), and on 2026-11-26 every place left in the training clips where a window could start in the pose by
calibration_frames was checked by eye (981, the clips' starts, middles and ends: 51 more starts cut or cut later), so
that
  * only calibration poses are cut -- arm raises, jumping jacks, spins, flapping, swimming, balancing ... that start
    with the arms out are left whole;
  * each cut ends where the actor leaves the pose: the arms down, or the first step / turn / bend / reach of the
    activity if that comes first -- nothing of the activity is cut;
  * a clip whose first caption describes the removed pose ("holds their arms out, lowers them, then walks") reads the
    first of its captions that does not; a clip whose captions all describe it keeps the pose (its text asks for it).

    cuts = reviewed()                       # {clip: (first frame kept, caption index)}
    start = calibration_frames(motion)      # the rule alone, (T, 263) features -> frames, 0 = none
"""
import json
import os

import numpy as np

RAISED, OVERHEAD, STRAIGHT, SIDEWAYS, UPRIGHT = 40.0, 120.0, 35.0, 0.7, 0.35
DOWN, SETTLE, WITHIN, MIN_CUT, START_MAX = 30.0, 1.0, 140, 3, 60
SPEED, HEIGHT, TURN, LIFT, RISE, BEND = 0.3, 0.05, 20.0, 0.05, 10.0, 40.0
_ARMS = ((16, 18, 20), (17, 19, 21))          # (shoulder, elbow, wrist), left and right
CUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_cuts.json")


def _joint(m, j):
    """Root-relative position of joint j (1..21) from the features' channels 4:67 (height absolute)."""
    return m[:, 4 + (j - 1) * 3: 4 + j * 3]


def arms(m):
    """(T, 263) -> (T, 2) each upper arm's angle from straight down, (T, 2) each elbow's bend, in degrees. Only the
    vertical axis is used, so the heading of the root-relative frame does not matter."""
    up, bend = [], []
    for s, e, w in _ARMS:
        u = _joint(m, e) - _joint(m, s)
        v = _joint(m, w) - _joint(m, e)
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        v = v / np.linalg.norm(v, axis=-1, keepdims=True)
        up.append(np.degrees(np.arccos(np.clip(-u[:, 1], -1, 1))))
        bend.append(np.degrees(np.arccos(np.clip((u * v).sum(-1), -1, 1))))
    return np.stack(up, 1), np.stack(bend, 1)


def _onset(m, up, bend):
    """The first frame >= 1 at which the activity has started (len(m) if never): the root moves (speed > SPEED m/s,
    height off by > HEIGHT m, heading turned > TURN deg), a foot lifts (> LIFT m), an arm goes back up (> RISE deg
    above its lowest so far), or an elbow bends (> BEND deg more than at the first frame)."""
    speed = np.linalg.norm(m[:, 1:3], axis=1) * 20
    height = np.abs(m[:, 3] - m[0, 3])
    turn = np.degrees(np.abs(np.cumsum(m[:, 0])))
    lift = np.maximum(_joint(m, 7)[:, 1] - _joint(m, 7)[0, 1], _joint(m, 8)[:, 1] - _joint(m, 8)[0, 1])
    rise = (up - np.minimum.accumulate(up, axis=0)).max(1)
    hit = (speed > SPEED) | (height > HEIGHT) | (turn > TURN) | (lift > LIFT) | (rise > RISE) | ((bend - bend[0]).max(1) > BEND)
    hit[0] = False
    k = np.flatnonzero(hit)
    return int(k[0]) if len(k) else len(m)


def calibration_frames(m, start=None):
    """The proposal rule: (T, 263) HumanML3D features -> the calibration frames at the clip's start (0 = none).
    The clip starts in the pose when it starts with its capture recording (`start`, frames from the recording's start,
    within START_MAX; None = unknown) and its first frame has the body upright (head >= UPRIGHT m above the pelvis)
    with both arms held out to the sides (each upper arm RAISED..OVERHEAD deg from straight down, pointing sideways,
    elbows bent <= STRAIGHT). The pose ends at the first of: the arms down (both within DOWN deg of straight down,
    then on while the mean still falls >= SETTLE deg a frame) and the activity's start (_onset), within WITHIN frames;
    a pose of fewer than MIN_CUT frames is not cut."""
    m = np.asarray(m, np.float64)
    if start is not None and start > START_MAX:
        return 0
    up, bend = arms(m)
    if not ((up[0] >= RAISED).all() and (up[0] <= OVERHEAD).all() and (bend[0] <= STRAIGHT).all()):
        return 0
    for s, e, _ in _ARMS:
        u = _joint(m, e)[0] - _joint(m, s)[0]
        if abs(u[0]) < SIDEWAYS * max(np.hypot(u[0], u[2]), 1e-9):
            return 0
    if _joint(m, 15)[0, 1] - m[0, 3] < UPRIGHT:
        return 0
    a = up.mean(1)
    down = np.flatnonzero((up <= DOWN).all(1))
    t = int(down[0]) if len(down) else len(m)
    while t + 1 < len(a) and a[t] - a[t + 1] >= SETTLE:
        t += 1
    t = min(t, _onset(m, up, bend))
    return t if MIN_CUT <= t <= WITHIN and t < len(m) else 0


def reviewed():
    """The reviewed cuts: {clip: (first frame kept, caption index)} for the originals (see the module's text)."""
    with open(CUTS) as f:
        return {k: (int(v["cut"]), int(v["caption"])) for k, v in json.load(f).items()}
