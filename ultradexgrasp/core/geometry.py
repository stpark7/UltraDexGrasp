"""Poses are world xyz in metres followed by a wxyz quaternion."""
import math


def quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2]


def pose_drift(a, b):
    """두 pose(7, wxyz) 사이의 (위치 m, 회전 rad) 차이."""
    if not a or not b:
        return None
    dp = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3])))
    dot = min(1.0, abs(sum(x * y for x, y in zip(a[3:7], b[3:7]))))
    return [round(dp, 6), round(2 * math.acos(dot), 6)]
