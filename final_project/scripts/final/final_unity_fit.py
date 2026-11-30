"""[최종] Unity 캐릭터(Ch35) 기준 맞춤 — 중간 단계 1·2 결과 다음에 실행.

⑦ 팔 뼈의 정면 방향을 원본 2D 와 일치 (깊이·길이 유지)               align_arms_to_2d
⑧ 양팔 대칭 안무 구간: 왼팔 = 오른팔 좌우 반전                      mirror_left_arm
⑨ 손이 허리 뒤로 가지 않게, 손-다리 관통 방지                        keep_hands_in_front, avoid_leg_penetration
⑩ Unity 배치(BlazeDataExtraction.cs)를 Python 으로 재현해
   캐릭터 발이 바닥을 뚫지 않게 높이 맞춤, 두 발 접지 IK, 몸통 관통 방지   simulate, fit_height, plant_both_feet, push_arms_out

실행:  python scripts/final/final_unity_fit.py
결과: data/output/final/final.npy, data/output/unity_csv/5_Final.csv
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
SKELETON_JSON = os.path.join(HERE, "ch35_skeleton.json")

from scripts.intermediate.step1_temporal_fix import FPS, detect_foot_contacts, find_npz, run_improve1, save, step3_smoothing  # noqa: E402
from scripts.intermediate.step2_arm_fix import ensemble_2d, facing_and_upright, image_to_world, load_pose2d, run_improve2  # noqa: E402


RAMP = 3
MIN_DIST = 0.15
LEGS = [(23, 25), (24, 26), (25, 27), (26, 28)]
ARMS = {"L": dict(sh=11, chain=[13, 15, 17, 19, 21], hands=[15, 19]),
        "R": dict(sh=12, chain=[14, 16, 18, 20, 22], hands=[16, 20])}


def _body_frame(P):
    lat = P[11] - P[12]
    lat = lat / np.linalg.norm(lat)
    up = (P[11] + P[12]) / 2 - (P[23] + P[24]) / 2
    up = up - (up @ lat) * lat
    up = up / np.linalg.norm(up)
    fw = np.cross(lat, up)
    return np.stack([lat, up, fw])


def mirror_left_arm(X, ranges):
    Y = X.copy()
    w = np.zeros(len(X))
    for a, b in ranges:
        for t in range(max(0, a - RAMP), min(len(X), b + RAMP + 1)):
            d = 0 if a <= t <= b else min(abs(t - a), abs(t - b))
            w[t] = max(w[t], 1 - d / (RAMP + 1))
    Rpairs = [(12, 14, 11, 13), (14, 16, 13, 15), (16, 18, 15, 17), (16, 20, 15, 19), (16, 22, 15, 21)]
    for t in np.where(w > 0)[0]:
        B = _body_frame(X[t])
        M = np.diag([-1.0, 1.0, 1.0])
        new = {11: X[t, 11]}
        for rp, rc, lp, lc in Rpairs:
            v = X[t, rc] - X[t, rp]
            vm = B.T @ (M @ (B @ v))
            L = np.linalg.norm(X[t, lc] - X[t, lp])
            new[lc] = new[lp] + vm / np.linalg.norm(vm) * L
        for j in (13, 15, 17, 19, 21):
            Y[t, j] = (1 - w[t]) * X[t, j] + w[t] * new[j]
    return Y, w


def _seg_dist(p, a, b):
    ab = b - a
    s = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    q = a + s * ab
    return np.linalg.norm(p - q), q


def _rotate(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def avoid_leg_penetration(X, min_dist=MIN_DIST, iters=6):
    T = len(X)
    need = {k: np.zeros(T) for k in ARMS}
    axes = {k: np.zeros((T, 3)) for k in ARMS}
    for side, A in ARMS.items():
        for t in range(T):
            best = None
            for h in A["hands"]:
                for a, b in LEGS:
                    d, q = _seg_dist(X[t, h], X[t, a], X[t, b])
                    if d < min_dist and (best is None or d < best[0]):
                        best = (d, q, h)
            if best is None:
                continue
            d, q, h = best
            sh = X[t, A["sh"]]
            arm = X[t, h] - sh
            push = X[t, h] - q
            push[1] = 0
            B = _body_frame(X[t])
            fw = B[2] if (X[t, 0] - (X[t, 11] + X[t, 12]) / 2) @ B[2] >= 0 else -B[2]
            push = push - min(0.0, push @ fw) * fw          # 몸 뒤쪽으로는 밀지 않음
            if np.linalg.norm(push) < 1e-6:
                push = X[t, A["sh"]] - (X[t, 23] + X[t, 24]) / 2
                push[1] = 0
            push = push / np.linalg.norm(push)
            axis = np.cross(arm, push)
            if np.linalg.norm(axis) < 1e-9:
                continue
            ang = np.arcsin(np.clip((min_dist - d) / max(np.linalg.norm(arm), 1e-6), 0, 1))
            need[side][t] = ang
            axes[side][t] = axis / np.linalg.norm(axis)
    Y = X.copy()
    applied = {}
    for side, A in ARMS.items():
        a = need[side]

        mx = np.array([a[max(0, t - 2):t + 3].max() for t in range(T)])
        sm = np.convolve(mx, np.ones(3) / 3, mode="same")
        ax = axes[side].copy()
        for t in range(T):
            if sm[t] > 0 and np.linalg.norm(ax[t]) == 0:
                k = np.argmin([abs(t - s) if np.linalg.norm(axes[side][s]) > 0 else 1e9 for s in range(max(0, t - 3), min(T, t + 4))])
                ax[t] = axes[side][max(0, t - 3) + k]
        for t in np.where(sm > 0)[0]:
            if np.linalg.norm(ax[t]) == 0:
                continue
            sh = Y[t, A["sh"]]
            ang = sm[t]
            for _ in range(iters):
                P = Y[t].copy()
                for j in A["chain"]:
                    P[j] = sh + _rotate(Y[t, j] - sh, ax[t], ang)
                dmin = min(_seg_dist(P[h], P[a], P[b])[0] for h in A["hands"] for a, b in LEGS)
                if dmin >= min_dist - 1e-3:
                    break
                ang += 0.03
            Y[t] = P
        applied[side] = np.where(sm > 0)[0].tolist()
    return Y, applied


def align_arms_to_2d(X, p2d, skip_frames=(), max_deg=90.0, vis_min=0.6, spread_px=25.0):
    med, _ = ensemble_2d(p2d)
    coef = image_to_world(med, X)
    front, _ = facing_and_upright(X)
    Sx = np.stack([p2d["video_mode"], p2d["static"], p2d["static_flip"]])
    spread = np.nanmax(np.linalg.norm(Sx[..., :2] - np.nanmedian(Sx[..., :2], 0), axis=-1), 0)
    skip = np.zeros(len(X), bool)
    skip[list(skip_frames)] = True
    Y = X.copy()
    log = {}
    T = len(X)
    for name, a, b, moved in [("왼위팔", 11, 13, [13, 15, 17, 19, 21]), ("오른위팔", 12, 14, [14, 16, 18, 20, 22]),
                              ("왼아래팔", 13, 15, [15, 17, 19, 21]), ("오른아래팔", 14, 16, [16, 18, 20, 22])]:
        dang = np.zeros(T)
        for t in range(T):
            if skip[t] or front[t] >= 45 or np.isnan(coef[t, 0]):
                continue
            if min(med[t, a, 3], med[t, b, 3]) < vis_min or max(spread[t, a], spread[t, b]) > spread_px:
                continue
            v2 = (med[t, b, :2] - med[t, a, :2]) * np.array([np.sign(coef[t, 0]), np.sign(coef[t, 2])])
            v = Y[t, b] - Y[t, a]
            L = np.linalg.norm(v)
            if np.linalg.norm(v2) < 1e-6 or L < 1e-6:
                continue
            a3 = np.arctan2(v[1], v[0])
            a2 = np.arctan2(v2[1], v2[0])
            d = (a2 - a3 + np.pi) % (2 * np.pi) - np.pi
            if abs(np.degrees(d)) > max_deg:
                continue
            dang[t] = d

        dm = np.array([np.median(dang[max(0, t - 2):t + 3]) for t in range(T)])
        dm = np.convolve(np.pad(dm, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        dm[skip] = 0
        n = 0
        for t in range(T):
            if abs(dm[t]) < np.radians(2):
                continue
            v = Y[t, b] - Y[t, a]
            L = np.linalg.norm(v)
            r = np.linalg.norm(v[:2])
            ang = np.arctan2(v[1], v[0]) + dm[t]
            nv = np.array([r * np.cos(ang), r * np.sin(ang), v[2]])
            d = Y[t, a] + nv - Y[t, b]
            for j in moved:
                Y[t, j] += d
            n += 1
        log[name] = dict(frames=n, median_abs_deg=round(float(np.degrees(np.median(np.abs(dm[np.abs(dm) > 0])))) if n else 0, 1))
    return Y, log


def keep_hands_in_front(X, margin=0.02):
    """어깨보다 낮은 손목이 몸통 앞뒤 기준면(어깨·골반을 지나는 면) 뒤에 있으면, 뒤에 있는 팔 관절을 기준면 바로 앞
    (margin)까지만 옮긴다 (허리 뒤로 손이 가는 동작 없음). 단안 깊이는 크기도 불확실하므로 앞으로 반사하지 않고
    몸 옆 평면으로 보내 팔이 몸 앞으로 과하게 튀지 않게 한다."""
    Y = X.copy()
    fixed = {"L": [], "R": []}
    for t in range(len(X)):
        B = _body_frame(X[t])
        fw = B[2] if (X[t, 0] - (X[t, 11] + X[t, 12]) / 2) @ B[2] >= 0 else -B[2]
        c = (X[t, 11] + X[t, 12]) / 2
        for side, (el, wr, hands) in {"L": (13, 15, (17, 19, 21)), "R": (14, 16, (18, 20, 22))}.items():
            if (X[t, wr] - c) @ fw >= 0 or (X[t, wr] - c) @ B[1] >= 0:
                continue
            for j in (el, wr) + hands:
                d = (X[t, j] - c) @ fw
                if d < margin:
                    Y[t, j] = X[t, j] + (margin - d) * fw
            fixed[side].append(t)
    # 반사 프레임과 아닌 프레임 경계에서 손이 튀지 않도록 보정량을 5프레임 평균으로 이어 붙임
    D = np.pad(Y - X, ((2, 2), (0, 0), (0, 0)), mode="edge")
    Dm = (D[:-4] + D[1:-3] + D[2:-2] + D[3:-1] + D[4:]) / 5
    return X + Dm, fixed


CHAR_SCALE = 4.0
HUMAN_SCALE = 5.0
CHEST_FRONT = 0.15 * CHAR_SCALE
CHEST_BACK = 0.12 * CHAR_SCALE


def _q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_character(path=SKELETON_JSON):
    """캐릭터 기본 자세의 뼈 길이·관절 높이·오프셋 (캐릭터 단위)"""
    ent = json.load(open(path, encoding="utf-8"))["bones"]
    bones = {}
    for e in ent:
        bones[e["name"]] = dict(parent=e["parent"], pos=np.array(e["pos"]), rot=_q2m(e["rot_xyzw"]))
    G = {}

    def glob(n):
        if n in G:
            return G[n]
        b = bones.get(n)
        if b is None or b["parent"] not in bones:
            G[n] = (np.eye(3), np.zeros(3)) if b is None else (b["rot"], b["pos"] * CHAR_SCALE)
            return G[n]
        R, P = glob(b["parent"])
        G[n] = (R @ b["rot"], P + R @ (b["pos"] * CHAR_SCALE))
        return G[n]

    for n in bones:
        glob(n)
    p = {k.replace("mixamorig:", ""): v[1] for k, v in G.items()}
    hips = p["Hips"]
    C = dict(
        off=dict(LUL=p["LeftUpLeg"] - hips, RUL=p["RightUpLeg"] - hips, LA=p["LeftArm"] - hips, RA=p["RightArm"] - hips),
        L=dict(thigh=np.linalg.norm(p["LeftLeg"] - p["LeftUpLeg"]), shin=np.linalg.norm(p["LeftFoot"] - p["LeftLeg"]),
               foot=np.linalg.norm(p["LeftToeBase"] - p["LeftFoot"]), toe=np.linalg.norm(p["LeftToe_End"] - p["LeftToeBase"]),
               upper=np.linalg.norm(p["LeftForeArm"] - p["LeftArm"]), fore=np.linalg.norm(p["LeftHand"] - p["LeftForeArm"]),
               hand=np.linalg.norm(p["LeftHandMiddle4"] - p["LeftHand"])),
        clear=dict(ankle=p["LeftFoot"][1], toebase=p["LeftToeBase"][1], toeend=p["LeftToe_End"][1]),
        hips_y=hips[1], shoulder_y=p["LeftArm"][1], half_w=abs(p["LeftArm"][0] - p["RightArm"][0]) / 2)
    return C


def unity_ma(P):
    """BlazePoseDataFile.cs: 불러온 뒤 ±2 프레임 이동평균 (in-place, 앞 프레임은 이미 평균된 값)"""
    Q = P.copy()
    T = len(Q)
    for t in range(T):
        Q[t] = Q[max(0, t - 2):min(T - 1, t + 2) + 1].mean(0)
    return Q


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def simulate(P, C):
    """데이터 (T,33,3) → Unity 캐릭터 관절 위치(캐릭터 단위) + 몸통 좌표축"""
    W = unity_ma(P) * np.array([-1.0, 1.0, -1.0]) * HUMAN_SCALE
    T = len(W)
    hip = (W[:, 23] + W[:, 24]) / 2
    right = W[:, 12] - W[:, 11]
    right[:, 1] = 0
    right = _unit(right)
    up = _unit((W[:, 11] + W[:, 12]) / 2 - hip)
    fwd = _unit(np.cross(right, up))
    up2 = np.cross(fwd, right)
    R = np.stack([right, up2, fwd], 2)
    S = {}
    rot = lambda o: np.einsum("tij,j->ti", R, o)
    for side, (a, k, an, toe, sh, el, wr, ul, ar) in {"L": (23, 25, 27, 31, 11, 13, 15, "LUL", "LA"),
                                                      "R": (24, 26, 28, 32, 12, 14, 16, "RUL", "RA")}.items():
        hj = hip + rot(C["off"][ul])
        kn = hj + C["L"]["thigh"] * _unit(W[:, k] - W[:, a])
        ank = kn + C["L"]["shin"] * _unit(W[:, an] - W[:, k])
        fd = _unit(W[:, toe] - W[:, an])
        tb = ank + C["L"]["foot"] * fd
        te = tb + C["L"]["toe"] * fd
        sp = hip + rot(C["off"][ar])
        e = sp + C["L"]["upper"] * _unit(W[:, el] - W[:, sh])
        fa = _unit(W[:, wr] - W[:, el])
        w = e + C["L"]["fore"] * fa
        hd = w + C["L"]["hand"] * fa
        S[side] = dict(ankle=ank, toebase=tb, toeend=te, shoulder=sp, elbow=e, wrist=w, handend=hd)
    S["hip"], S["rot"] = hip, R
    return S


def foot_clearance(S, C):
    """캐릭터 발이 바닥보다 얼마나 위에 있나 (음수 = 침투). 기본 자세 높이를 0 기준으로."""
    c = []
    for side in ("L", "R"):
        c.append(np.minimum.reduce([S[side]["ankle"][:, 1] - C["clear"]["ankle"],
                                    S[side]["toebase"][:, 1] - C["clear"]["toebase"],
                                    S[side]["toeend"][:, 1] - C["clear"]["toeend"]]))
    return np.stack(c, 1)


def fit_height(P, contact, C, fps=30.0, cutoff=2.0):
    """전신 수직 이동만으로 Unity 캐릭터 발이 바닥에 닿게/뚫지 않게 (데이터 단위로 반환)"""
    from scipy.signal import butter, filtfilt
    S = simulate(P, C)
    clr = foot_clearance(S, C)
    need = -clr.min(1) / HUMAN_SCALE
    T = len(P)
    any_c = contact.any(1)

    tgt = np.full(T, np.nan)
    for t in np.where(any_c)[0]:
        tgt[t] = -min(clr[t, s] for s in (0, 1) if contact[t, s]) / HUMAN_SCALE
    idx = np.where(~np.isnan(tgt))[0]
    g = np.interp(np.arange(T), idx, tgt[idx]) if len(idx) else np.zeros(T)
    b, a = butter(2, cutoff / (fps / 2))
    g = filtfilt(b, a, g)
    g = np.maximum(g, need)
    Y = P.copy()
    Y[..., 1] += g[:, None]

    for _ in range(6):
        c2 = foot_clearance(simulate(Y, C), C).min(1)
        add = np.maximum(0, -c2) / HUMAN_SCALE
        if add.max() < 1e-4:
            break
        add = np.array([add[max(0, t - 2):t + 3].max() for t in range(T)])
        Y[..., 1] += add[:, None]
        g = g + add
    return Y, g, clr


def _rot_toward(v, target, ang):
    """v 를 target 쪽으로 ang 만큼 회전 (같은 평면)"""
    axis = np.cross(v, target)
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return v
    axis /= n
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def inside_torso(S, C, t, pt):
    R = S["rot"][t]
    q = R.T @ (pt - S["hip"][t])
    top = C["shoulder_y"] - C["hips_y"] + 0.05 * CHAR_SCALE
    return abs(q[0]) < C["half_w"] * 0.9 and -0.05 * CHAR_SCALE < q[1] < top and -CHEST_BACK < q[2] < CHEST_FRONT


def hand_behind(S, C, t, pt):
    """어깨보다 낮은 손(손목·손끝)이 캐릭터 골반 중심면보다 뒤 (허리 뒤로 손이 가는 동작은 없음)"""
    q = S["rot"][t].T @ (pt - S["hip"][t])
    return q[1] < C["shoulder_y"] - C["hips_y"] and q[2] < 0


def push_arms_out(P, C, max_deg=70, step_deg=4):
    """(손이 허리 뒤로 간 경우 포함) 캐릭터 팔꿈치·손목·손끝이 몸통 상자 안이면 데이터 팔 방향을 몸 앞쪽으로 회전 (뼈 길이 유지)"""
    Y = P.copy()
    S = simulate(Y, C)
    T = len(Y)
    fixed = []
    for t in range(T):
        fw_u = S["rot"][t][:, 2]
        fw_d = fw_u * np.array([-1.0, 1.0, -1.0])
        changed = False
        for side, (sh, el, wr, hands) in {"L": (11, 13, 15, (17, 19, 21)), "R": (12, 14, 16, (18, 20, 22))}.items():
            ss = {k: v[t] for k, v in S[side].items()}

            if inside_torso(S, C, t, ss["elbow"]):
                u = Y[t, el] - Y[t, sh]
                L = np.linalg.norm(u)
                ud = u / L
                for k in range(1, int(max_deg / step_deg) + 1):
                    cand = _rot_toward(ud, fw_d, np.radians(step_deg * k))
                    e_u = ss["shoulder"] + C["L"]["upper"] * (cand * np.array([-1, 1, -1]))
                    if not inside_torso(S, C, t, e_u):
                        d = Y[t, sh] + cand * L - Y[t, el]
                        for j in (el, wr) + hands:
                            Y[t, j] += d
                        ss["elbow"] = e_u
                        changed = True
                        break

            fa = Y[t, wr] - Y[t, el]
            Lf = np.linalg.norm(fa)
            fd = fa / Lf
            e_u = ss["elbow"]
            fu = fd * np.array([-1, 1, -1])
            w_u, h_u = e_u + C["L"]["fore"] * fu, e_u + (C["L"]["fore"] + C["L"]["hand"]) * fu
            bad = lambda w, h: (inside_torso(S, C, t, w) or inside_torso(S, C, t, h)  # noqa: E731
                                or hand_behind(S, C, t, w) or hand_behind(S, C, t, h))
            if bad(w_u, h_u):
                for k in range(1, int(max_deg / step_deg) + 1):
                    cand = _rot_toward(fd, fw_d, np.radians(step_deg * k))
                    cu = cand * np.array([-1, 1, -1])
                    if not bad(e_u + C["L"]["fore"] * cu, e_u + (C["L"]["fore"] + C["L"]["hand"]) * cu):
                        d = Y[t, el] + cand * Lf - Y[t, wr]
                        for j in (wr,) + hands:
                            Y[t, j] += d
                        changed = True
                        break
                else:                                         # 아래팔만으로 안 되면 위팔도 앞으로
                    u = Y[t, el] - Y[t, sh]
                    L = np.linalg.norm(u)
                    for k in range(1, int(max_deg / step_deg) + 1):
                        cand = _rot_toward(u / L, fw_d, np.radians(step_deg * k))
                        e2 = ss["shoulder"] + C["L"]["upper"] * (cand * np.array([-1, 1, -1]))
                        if not bad(e2 + C["L"]["fore"] * fu, e2 + (C["L"]["fore"] + C["L"]["hand"]) * fu):
                            d = Y[t, sh] + cand * L - Y[t, el]
                            for j in (el, wr) + hands:
                                Y[t, j] += d
                            changed = True
                            break
            # 팔을 내린 자세에서 팔꿈치가 캐릭터 몸 뒤쪽으로 꺾이면(과신전) 아래팔을 위팔 축 기준으로 앞쪽 반사
            e_u, s_u = ss["elbow"], ss["shoulder"]
            u_u = e_u - s_u
            if (S["rot"][t].T @ u_u)[1] < 0:
                ud = u_u / np.linalg.norm(u_u)
                fu = _unit(Y[t, wr] - Y[t, el]) * np.array([-1, 1, -1])
                n = fw_u - (fw_u @ ud) * ud
                if np.linalg.norm(n) > 1e-6 and fu @ (n / np.linalg.norm(n)) < 0:
                    n_d = (n / np.linalg.norm(n)) * np.array([-1, 1, -1])
                    for j in (wr,) + hands:
                        Y[t, j] = Y[t, j] - 2 * ((Y[t, j] - Y[t, el]) @ n_d) * n_d
                    changed = True
        if changed:
            fixed.append(t)

    D = np.pad(Y - P, ((2, 2), (0, 0), (0, 0)), mode="edge")      # 보정량을 5프레임 평균으로 이어 붙임 (손이 튀지 않게)
    out = P + (D[:-4] + D[1:-3] + D[2:-2] + D[3:-1] + D[4:]) / 5
    return out, fixed


def plant_both_feet(P, contact, C, max_drop_cm=15.0, iters=3):
    """두 발 모두 접지인 프레임에서, Unity 캐릭터 기준으로 뜬 발을 2관절 IK(엉덩이–무릎–발목, 캐릭터 다리 길이)로"""
    Y = P.copy()
    a_len, b_len = C["L"]["thigh"], C["L"]["shin"]
    planted = []
    flip = np.array([-1.0, 1.0, -1.0])
    for _ in range(iters):
        S = simulate(Y, C)
        clr = foot_clearance(S, C)
        changed = False
        for t in np.where(contact.all(1))[0]:
            for s, (hj_i, kn_i, an_i, foot_js, side) in enumerate([(23, 25, 27, (29, 31), "L"), (24, 26, 28, (30, 32), "R")]):
                f = clr[t, s]
                if f <= 0.08 or f > max_drop_cm / 100 * 4:
                    continue

                hipc = S["hip"][t] + S["rot"][t] @ C["off"]["LUL" if side == "L" else "RUL"]
                ank = S[side]["ankle"][t]
                kn = ank - b_len * _unit(ank - (hipc + a_len * _unit(Y[t, kn_i] * flip - Y[t, hj_i] * flip)))
                tgt = ank - np.array([0, f, 0])
                d_vec = tgt - hipc
                d = min(np.linalg.norm(d_vec), a_len + b_len - 1e-3)
                u = d_vec / np.linalg.norm(d_vec)
                n = np.cross(kn - hipc, ank - hipc)
                if np.linalg.norm(n) < 1e-6:
                    continue
                n /= np.linalg.norm(n)
                w = np.cross(n, u)
                if (kn - hipc) @ w < 0:
                    w = -w
                ca = np.clip((a_len ** 2 + d ** 2 - b_len ** 2) / (2 * a_len * d), -1, 1)
                kn2 = hipc + a_len * (ca * u + np.sqrt(1 - ca ** 2) * w)
                an2 = hipc + u * d
                th_dir = _unit(kn2 - hipc) * flip
                sh_dir = _unit(an2 - kn2) * flip
                Lt = np.linalg.norm(Y[t, kn_i] - Y[t, hj_i])
                Ls = np.linalg.norm(Y[t, an_i] - Y[t, kn_i])
                new_k = Y[t, hj_i] + th_dir * Lt
                new_a = new_k + sh_dir * Ls
                da = new_a - Y[t, an_i]
                Y[t, kn_i] = new_k
                Y[t, an_i] = new_a
                for j in foot_js:
                    Y[t, j] += da
                planted.append((side, int(t)))
                changed = True
        if not changed:
            break
    return Y, sorted(set(planted))


def ensure_no_penetration(P, C, iters=8):
    """마지막 안전장치: Unity 재현으로 남은 바닥 침투만큼 몸 전체를 올림 (앞뒤 2프레임 최대값으로 부드럽게)"""
    Y = P.copy()
    T = len(Y)
    for _ in range(iters):
        c2 = foot_clearance(simulate(Y, C), C).min(1)
        add = np.maximum(0, -c2) / HUMAN_SCALE
        if add.max() < 1e-4:
            break
        add = np.array([add[max(0, t - 2):t + 3].max() for t in range(T)])
        Y[..., 1] += add[:, None]
    return Y


def _rotate_unit(v, axis, ang):
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def hands_in_front_rigid(P, C, margin=0.1, step_deg=2, max_deg=120, iters=6):
    """마지막 단계: 캐릭터 손(손목·손끝)이 어깨보다 낮은데 몸 중심면 뒤에 있으면 팔 전체를 어깨 기준으로
    몸 앞쪽으로 필요한 최소 각도만 강체 회전(팔꿈치 각도·뼈 길이 유지). 회전각은 [1,2,1]/4 로 이어 붙이고 반복해 남은 프레임을 마저 보정한다."""
    flip = np.array([-1.0, 1.0, -1.0])
    Y = P.copy()
    T = len(Y)
    sides = {"L": (11, 13, 15, (17, 19, 21)), "R": (12, 14, 16, (18, 20, 22))}
    for _ in range(iters):
        S = simulate(Y, C)
        changed = False
        for side, (sh, el, wr, hands) in sides.items():
            need = np.zeros(T)
            axes = np.zeros((T, 3))
            for t in range(T):
                R, h = S["rot"][t], S["hip"][t]
                loc = lambda p: R.T @ (p - h)  # noqa: E731
                w, hd = loc(S[side]["wrist"][t]), loc(S[side]["handend"][t])
                if w[1] >= C["shoulder_y"] - C["hips_y"] or min(w[2], hd[2]) >= margin:
                    continue
                fw_d = R[:, 2] * flip
                arm = Y[t, wr] - Y[t, sh]
                axis = np.cross(arm, fw_d)
                if np.linalg.norm(axis) < 1e-9:
                    continue
                axis /= np.linalg.norm(axis)
                su = S[side]["shoulder"][t]
                for k in range(1, int(max_deg / step_deg) + 1):
                    a = np.radians(step_deg * k)
                    ed = _unit(_rotate_unit(Y[t, el] - Y[t, sh], axis, a)) * flip
                    fd = _unit(_rotate_unit(Y[t, wr] - Y[t, el], axis, a)) * flip
                    e_u = su + C["L"]["upper"] * ed
                    w_u = e_u + C["L"]["fore"] * fd
                    h_u = w_u + C["L"]["hand"] * fd
                    if min(loc(w_u)[2], loc(h_u)[2]) >= margin:
                        need[t], axes[t] = a, axis
                        break
            if not need.any():
                continue
            env = np.convolve(np.pad(need, 1, mode="edge"), np.array([0.25, 0.5, 0.25]), mode="valid")
            idx = np.where(need > 0)[0]
            for t in np.where(env > 0)[0]:
                axis = axes[idx[np.argmin(np.abs(idx - t))]]
                for j in (el, wr) + hands:
                    Y[t, j] = Y[t, sh] + _rotate_unit(Y[t, j] - Y[t, sh], axis, env[t])
            changed = True
        if not changed:
            break
    return Y


OUT = os.path.join(ROOT, "data", "output", "final")
SYM_RANGES = [(18, 55), (81, 114)]   # 원본 영상에서 양팔이 대칭 동작(밖→안으로 모아 X자)을 하는 구간
FLAT_FOOT_DY = 0.10                  # 발목–발끝 높이 차가 이보다 작으면 평평하게 디딘 발


def limit_flat_foot_pitch(X, contact, pitch_deg):
    """평평하게 디딘 발의 발끝 아래 기울기를 캐릭터 기본 기울기로 제한 (발뒤꿈치를 든 발은 그대로)."""
    Y = X.copy()
    p = np.radians(pitch_deg)
    for side, (a, toe) in enumerate([(27, 31), (28, 32)]):
        for t in np.where(contact[:, side])[0]:
            v = Y[t, toe] - Y[t, a]
            if (Y[t, a, 1] - Y[t, toe, 1]) >= FLAT_FOOT_DY:
                continue
            hz = np.array([v[0], 0, v[2]])
            if np.degrees(np.arctan2(-v[1], np.linalg.norm(hz))) <= pitch_deg or np.linalg.norm(hz) < 1e-6:
                continue
            Y[t, toe] = Y[t, a] + (hz / np.linalg.norm(hz) * np.cos(p) - np.array([0, 1.0, 0]) * np.sin(p)) * np.linalg.norm(v)
    return Y


def run_final(r1, r2, p2d):
    C = load_character()
    foot_pitch = np.degrees(np.arcsin((C["clear"]["ankle"] - C["clear"]["toebase"]) / C["L"]["foot"]))
    skip = [f for x in (d["frame"] for d in r2["xcross_log"]) for f in range(x - 2, x + 3) if 0 <= f < len(r1["raw"])]
    x, _ = align_arms_to_2d(r2["depth"], p2d, skip_frames=skip)
    x, _ = mirror_left_arm(x, SYM_RANGES)
    x, _ = keep_hands_in_front(x)
    x = step3_smoothing(x, FPS)
    x, _ = avoid_leg_penetration(x)
    for _ in range(4):                 # 평균으로 이어 붙여 덜 옮겨진 프레임을 반복해서 마저 보정
        x, _ = push_arms_out(x, C)
    x, _ = keep_hands_in_front(x)   # 스무딩·몸통 관통 방지 뒤 남은 프레임 다시 확인
    contact, _ = detect_foot_contacts(x, r1["vis1"], FPS)
    x = hands_in_front_rigid(x, C)
    x = limit_flat_foot_pitch(x, contact, foot_pitch)
    x, _, _ = fit_height(x, contact, C, FPS)
    x, _ = plant_both_feet(x, contact, C)
    return ensure_no_penetration(x, C)


if __name__ == "__main__":
    r1 = run_improve1(find_npz())
    p2d = load_pose2d()
    final = run_final(r1, run_improve2(r1, p2d), p2d)
    save(final, "final", "5_Final", out=OUT)
