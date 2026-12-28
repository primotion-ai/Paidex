"""Native right-first poses to left-first Paidex optical slots and back."""

import numpy as np

DUAL2 = {
    "assembly",
    "cabinet_retrieval",
    "childproof_bottle",
    "hanoi",
    "microwave_cook",
    "photograph",
    "unlock_phone",
}
SINGLE2 = {
    "card_swiping",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "insert_usb",
    "pick_bucket",
    "pipette_transfer",
    "power_screwdriving",
    "safe_unlocking",
    "water_plant",
    "weigh_boxes",
}
WIDTH = 62
I6 = np.array([1, 0, 0, 0, 1, 0], dtype="f")


def dual(task):
    if task not in SINGLE2 | DUAL2:
        raise ValueError(f"Unknown DexJoCo2 task: {task}")
    return task in DUAL2


def six(r):
    return np.concatenate((r[..., 0], r[..., 1]), -1)


def rot(x):
    a, b = x[..., :3], x[..., 3:]

    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(n < 1.0e-8):
            raise ValueError("Degenerate rotation")
        return v / n

    a = unit(a)
    c = unit(np.cross(a, b))
    return np.stack((a, np.cross(c, a), c), -1)


LAYOUT = "paidex_optical_sharpa22_bench_core_v1"
# Gather native absolute angles in Wuji order, retaining Bench2Dex signs for the shared 20.
SHARPA = [0, 1, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11, 13, 12, 14, 15, 17, 16, 18, 19, 20, 21]
# Extra coordinates live outside both 29-wide blocks, in left then right order.
EXTRA_NAMES = ("pinky_CMC", "thumb_MCP_AA")
EXTRA_SOURCES = (25, 10, 54, 39)
RIGHT_NEGATIVE = (43, 47, 51, 55)


def signs(h):
    return np.array([-1 if j in RIGHT_NEGATIVE else 1 for j in slots(h)[0]], dtype="f")


WRIST = np.array([*range(9), *range(29, 38)])
JOINT_NAMES = [
    f"{finger}.{j}"
    for finger in ["thumb", "index", "middle", "ring", "little"]
    for j in (
        ["CMC_FE", "CMC_AA", "MCP_FE", "IP"] if finger == "thumb" else ["MCP_FE", "MCP_AA", "PIP", "DIP"]
    )
]


def slots(h):
    # h=0 always left. Preserve BOTH 29-wide pretrained blocks even for a single hand.
    return [*range(29 * h + 9, 29 * h + 29), 58 + 2 * h, 59 + 2 * h], SHARPA


def mask(both):
    m = np.zeros(WIDTH, bool)
    for h in [0, 1] if both else [1]:
        m[h * 29 : h * 29 + 9] = True
        m[slots(h)[0]] = True
    return m


def layout():
    return {
        "id": LAYOUT,
        "frame": "ego_opencv",
        "core_joints": JOINT_NAMES,
        "hands": {
            k: {
                "wrist": list(range(h * 29, h * 29 + 9)),
                "joint_slots": slots(h)[0],
                "gather_native": slots(h)[1],
                "joint_signs": signs(h).tolist(),
                "inactive": [],
            }
            for h, k in enumerate(["left", "right"])
        },
        "extras": list(EXTRA_NAMES),
        "state_width": WIDTH,
        "action_width": WIDTH,
        "locked_native": {},
    }


def encode(x, bimanual, T):
    """T maps the observation optical frame into the native frame."""
    T = np.asarray(T, dtype=np.float64)
    a = np.asarray(x, dtype=np.float64)
    w = 31
    if a.shape[-1] not in ((2 * w,) if bimanual else (w, 2 * w)):
        raise ValueError(a.shape)
    prefix = a.shape[:-1]
    out = np.zeros((*prefix, WIDTH), dtype="f")
    for i in range(1 + int(bimanual)):
        h = 1 - i
        off = 29 * h
        side = a[..., i * w : i * w + w]
        if not np.isfinite(side).all():
            raise ValueError("Nonfinite data")
        p = side[..., 22:25]
        j = side[..., :22]
        r = rot(side[..., 25:31])
        if not np.allclose(six(r), side[..., 25:31], atol=0.002):
            raise ValueError("Bad 6D columns")
        out[..., off : off + 3] = (p - T[:3, 3]) @ T[:3, :3]
        out[..., off + 3 : off + 9] = six(T[:3, :3].T @ r)
        dst, src = slots(h)
        out[..., dst] = j[..., src] * signs(h)
    return out


def decode(x, bimanual, T, fmt="native"):
    T = np.asarray(T, dtype=np.float64)
    a = np.asarray(x, dtype=np.float64)
    if a.shape[-1] != WIDTH:
        raise ValueError(a.shape)
    native = []
    for h in [1, 0] if bimanual else [1]:
        k = h * 29
        p = a[..., k : k + 3] @ T[:3, :3].T + T[:3, 3]
        r = T[:3, :3] @ rot(a[..., k + 3 : k + 9])
        dst, src = slots(h)
        j = (a[..., dst] * signs(h))[..., np.argsort(src)]
        if fmt != "native":
            raise ValueError("Expected midpoint hand-first actions")
        native.extend([j, p, six(r)])
    return np.concatenate(native, -1)


def wrists(a):
    return a[..., WRIST].reshape(*a.shape[:-1], 2, 9)


def rel(a, s):
    u = wrists(a)
    b = wrists(s)[..., None, :, :]
    # Padded wrists never enter the loss. Use an identity only for valid SO(3) arithmetic.
    active = np.any(b[..., 3:9] != 0, axis=-1, keepdims=True)
    base = rot(np.where(active, b[..., 3:9], I6))
    target = rot(np.where(active, u[..., 3:9], I6))
    u[..., :3] -= b[..., :3]
    u[..., 3:9] = six(base.swapaxes(-1, -2) @ target) - I6
    return u


class Norm:
    def __init__(self, stats):
        if stats.get("layout") != layout() or stats["version"] != 2 or stats["fit_split"] != "train":
            raise ValueError("Wrong frame or joint layout; rebuild optical manifest")
        self.offset, self.scale, self.ao, self.asc = [
            np.array(stats[k], dtype="f")
            for k in ("state_offset", "state_scale", "action_offset", "action_scale")
        ]
        self.w = np.array(stats["wrist_stepwise"]["scale"], dtype="f")
        if self.w.shape != (32, 2, 9) or not all(
            np.isfinite(y).all() and (y > 0).all() for y in (self.w, self.scale, self.asc)
        ):
            raise ValueError("Bad scale")

    def mask(self, bimanual):
        return mask(bimanual)

    def state(self, anchor, bimanual):
        return np.where(self.mask(bimanual), (anchor - self.offset) / self.scale, 0.0).astype("f")

    def action(self, anchor, actions, valid, clip=True):
        y = (actions - self.ao) / self.asc
        u = rel(actions, anchor) / self.w
        y[..., WRIST] = (np.clip(u, -2.0, 2.0) if clip else u).reshape(*actions.shape[:-1], 18)
        return np.where(valid, y, 0.0).astype("f")

    def absolute(self, y, anchor, bimanual):
        out = y * self.asc + self.ao
        for h in [0, 1] if bimanual else [1]:
            k = 29 * h
            v = y[..., k : k + 9] * self.w[:, h, :]
            out[..., k : k + 3] = anchor[..., None, k : k + 3] + v[..., :3]
            out[..., k + 3 : k + 9] = six(rot(anchor[..., None, k + 3 : k + 9]) @ rot(v[..., 3:9] + I6))
        return np.where(self.mask(bimanual), out, 0.0)
