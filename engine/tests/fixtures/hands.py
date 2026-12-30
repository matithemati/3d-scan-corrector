"""An invented hand: a left one that hangs down, seen from its back when looking from the front."""

import numpy as np

from scan_engine.geometry.hand import Hand


def hand(left=True, curl=0.12, spread=1.0, size=1.0, at=(0.0, 0.0, 0.0)) -> Hand:
    """`curl` bends each joint of the fingers towards the palm (radians)."""
    # The person's left hand with its back to the front has the thumb on the person's right (-x).
    joints = np.zeros((21, 3))
    fingers = {
        5: ((-24, -88, 0), -0.10, (44, 26, 21)),
        9: ((-3, -92, 3), 0.0, (48, 30, 22)),
        13: ((16, -86, 1), 0.10, (44, 28, 22)),
        17: ((33, -76, -4), 0.24, (35, 21, 19)),
    }
    for first, (root, aside, bones) in fingers.items():
        joints[first] = root
        for k, bone in enumerate(bones):
            bend = 0.1 + curl * (k + 1)
            way = [
                np.sin(aside * spread) * np.cos(bend),
                -np.cos(aside * spread) * np.cos(bend),
                -np.sin(bend),
            ]
            joints[first + k + 1] = joints[first + k] + bone * np.array(way)
    joints[1:5] = [(-24, -22, -10), (-44, -52, -16), (-56, -80, -18), (-64, -106, -20)]
    joints *= size
    arm = np.array([0.05, 1.0, 0.0])
    if not left:
        joints[:, 0] *= -1
        arm[0] *= -1
    return Hand(left, joints + np.array(at), arm / np.linalg.norm(arm))
