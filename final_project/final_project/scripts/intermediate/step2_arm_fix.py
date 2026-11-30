"""[중간 단계 2] 2D 근거로 팔 오류 복원 — 중간 단계 1 결과 다음에 실행.

⑤ X자 팔 교차: 가려진 왼손목을 수동 키프레임(manual_keyframes.csv)과 2D 랜드마크로 복원   correct_xcross
⑥ 팔 깊이(앞/뒤) 부호가 짧게 뒤집히는 프레임을 2D 원근 + Viterbi 로 보정                fix_arm_depth_sign
2D 랜드마크(_pose2d.npz)가 없으면 원본 영상에서 먼저 추출한다 (extract_2d).

실행:  python scripts/intermediate/step2_arm_fix.py
결과: data/output/2_xcross_arm_depth/, data/output/unity_csv/4_Improve2_XCross_ArmDepth.csv
"""
import os
import sys
from glob import glob

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

from scripts.intermediate.step1_temporal_fix import (FPS, find_npz, run_improve1, save,  # noqa: E402
                                                     step3_smoothing, step4_height)


FRONT_YAW_DEG = 30.0
UPRIGHT_DEG = 25.0
MIN_VIS = 0.5
REF_JOINTS = [0, 11, 12, 23, 24, 25, 26]
ARM = dict(shoulder=11, elbow=13, wrist=15, hand=[17, 19, 21])
OTHER_WRIST = 16


def _lateral(P, j):
    c = (P[:, 11] + P[:, 12]) / 2
    half = np.linalg.norm(P[:, 11, :2] - P[:, 12, :2], axis=1) / 2
    ax = P[:, 11, :2] - P[:, 12, :2]
    ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    return ((P[:, j, :2] - c[:, :2]) * ax).sum(1) / half


def facing_and_upright(X):
    r = X[:, 12] - X[:, 11]
    yaw = np.degrees(np.arctan2(r[:, 2], r[:, 0]))
    yaw = (yaw + 180) % 360 - 180
    front = np.abs(np.abs(yaw) - 180)
    up = (X[:, 11] + X[:, 12]) / 2 - (X[:, 23] + X[:, 24]) / 2
    tilt = np.degrees(np.arccos(np.clip(up[:, 1] / np.linalg.norm(up, axis=1), -1, 1)))
    return front, tilt


def ensemble_2d(p2d):
    """세 2D 추정의 중앙값과, 손목 좌우 위치 불일치(어깨 반폭 단위)."""
    S = np.stack([p2d["video_mode"], p2d["static"], p2d["static_flip"]])
    med = np.nanmedian(S, axis=0)
    lat = np.stack([_lateral(s[..., :2] * [1, -1], ARM["wrist"]) for s in S])
    spread = np.nanmax(lat, axis=0) - np.nanmin(lat, axis=0)
    return med, spread


def image_to_world(med2d, X):
    """프레임별 2D(u,v) → world(x,y) 선형 대응 (x = a·u + b, y = c·v + d)."""
    T = len(X)
    coef = np.full((T, 4), np.nan)
    for t in range(T):
        u, v = med2d[t, REF_JOINTS, 0], med2d[t, REF_JOINTS, 1]
        if np.isnan(u).any():
            continue
        a, b = np.polyfit(u, X[t, REF_JOINTS, 0], 1)
        c, d = np.polyfit(v, X[t, REF_JOINTS, 1], 1)
        coef[t] = a, b, c, d
    return coef


def _solve_z(anchor, xy, L, z_ref):
    dxy2 = ((xy - anchor[:2]) ** 2).sum()
    if dxy2 >= L ** 2:
        return anchor[2], False
    dz = np.sqrt(L ** 2 - dxy2)
    z1, z2 = anchor[2] + dz, anchor[2] - dz
    return (z1 if abs(z1 - z_ref) <= abs(z2 - z_ref) else z2), True


def load_keyframes(path):
    import pandas as pd
    return pd.read_csv(path)


def correct_xcross(X, V, p2d, keyframes, kf_reach=3):
    """수동 키프레임 기반 X-cross 왼손목 복원."""
    T = len(X)
    front, tilt = facing_and_upright(X)
    med, spread = ensemble_2d(p2d)
    coef = image_to_world(med, X)
    lat3d_l, lat3d_r = _lateral(X, ARM["wrist"]), _lateral(X, OTHER_WRIST)
    safe = (front < FRONT_YAW_DEG) & (tilt < UPRIGHT_DEG) & ~np.isnan(coef[:, 0])

    kf = keyframes[keyframes.joint == 15]
    ok = kf[kf.status == "ok"].sort_values("frame")
    bad = kf[kf.status != "ok"].frame.astype(int).tolist()

    kfs = []
    for _, r in ok.iterrows():
        f = int(r.frame)
        e = med[f, 13, :2]
        m = med[f, 15, :2] - e
        g = np.array([r.u, r.v]) - e
        s_ = np.linalg.norm(g) / np.linalg.norm(m)
        th = np.arctan2(g[1], g[0]) - np.arctan2(m[1], m[0])
        th = (th + np.pi) % (2 * np.pi) - np.pi
        kfs.append((f, s_, th))
    frames_k = np.array([k[0] for k in kfs])

    groups = np.split(np.arange(len(kfs)), np.where(np.diff(frames_k) > 2 * kf_reach)[0] + 1)
    scale = np.ones(T)
    rot = np.zeros(T)
    weight = np.zeros(T)
    for g in groups:
        fk = frames_k[g]
        sk = np.array([kfs[i][1] for i in g])
        tk = np.array([kfs[i][2] for i in g])
        lo, hi = fk[0] - kf_reach, fk[-1] + kf_reach
        for t in range(max(0, lo), min(T, hi + 1)):
            scale[t] = np.interp(t, fk, sk)
            rot[t] = np.interp(t, fk, tk)
            d = 0 if fk[0] <= t <= fk[-1] else min(abs(t - fk[0]), abs(t - fk[-1]))
            weight[t] = 1.0 if d <= 1 else max(0.0, 1 - (d - 1) / kf_reach)
    low_conf = np.zeros(T, bool)
    for f in bad:
        low_conf[max(0, f - 1):f + 2] = True
    apply = (weight > 0) & safe & ~low_conf
    skipped_unsafe = (weight > 0) & ~safe

    Lf = np.median(np.linalg.norm(X[:, 15] - X[:, 13], axis=1))
    Y = X.copy()
    lat2d_corr = _lateral(med[..., :2] * [1, -1], ARM["wrist"])
    w2d = med[:, 15, :2].copy()
    log = []
    for t in np.where(apply)[0]:
        e = med[t, 13, :2]
        m = med[t, 15, :2] - e
        c, s_ = np.cos(rot[t]), np.sin(rot[t])
        g = scale[t] * np.array([c * m[0] - s_ * m[1], s_ * m[0] + c * m[1]])
        w_img = e + m + weight[t] * (g - m)
        w2d[t] = w_img
        a, b, cc, d = coef[t]
        w_xy = np.array([a * w_img[0] + b, cc * w_img[1] + d])

        e_xy_img = np.array([a * e[0] + b, cc * e[1] + d])
        w_xy = X[t, 13, :2] + (w_xy - e_xy_img)
        wz, kept = _solve_z(X[t, 13], w_xy, Lf, X[t, 15, 2])
        if not kept:
            v = w_xy - X[t, 13, :2]
            w_xy = X[t, 13, :2] + v / np.linalg.norm(v) * Lf
        new_w = np.array([*w_xy, wz])
        dlt = new_w - X[t, 15]
        Y[t, 15] = new_w
        for h in ARM["hand"]:
            Y[t, h] = X[t, h] + dlt
        log.append(dict(frame=int(t), weight=round(float(weight[t]), 2), scale=round(float(scale[t]), 3),
                        rot_deg=round(float(np.degrees(rot[t])), 1),
                        lat3d_before=round(float(lat3d_l[t]), 3),
                        wrist_shift_mm=round(float(np.linalg.norm(dlt) * 1000)), fore_len_kept=bool(kept)))
    pts = np.c_[w2d[:, 0], -w2d[:, 1]]
    tmp = med[..., :2].copy() * [1, -1]
    tmp[:, 15] = pts
    lat2d_corr = _lateral(tmp, ARM["wrist"])
    idx = np.where(apply)[0]
    segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []
    info = dict(front=front, tilt=tilt, lat3d_l=lat3d_l, lat3d_r=lat3d_r, lat2d_l=lat2d_corr,
                lat2d_mp=_lateral(med[..., :2] * [1, -1], ARM["wrist"]), spread=spread,
                candidate=weight > 0, target=weight > 0, low_conf=low_conf, apply=apply, skipped_unsafe=skipped_unsafe,
                coef=coef, med2d=med, wrist2d_corrected=w2d, keyframes=frames_k,
                segments=[(int(s[0]), int(s[-1])) for s in segs])
    return Y, log, info


SWITCH_MAX = 0.35
SWITCH_COST = 50.0
MAX_RUN = 10
FRONT_MAX = 45.0
MIN_VIS = 0.5
BONES = [("왼위팔", 11, 13, [13, 15, 17, 19, 21]), ("오른위팔", 12, 14, [14, 16, 18, 20, 22]),
         ("왼아래팔", 13, 15, [15, 17, 19, 21]), ("오른아래팔", 14, 16, [16, 18, 20, 22])]


def _viterbi_sign(z3, m, valid):
    T = len(z3)
    st = np.array([1.0, -1.0])
    cost = np.zeros((T, 2))
    back = np.zeros((T, 2), int)
    obs = lambda t: np.where(np.sign(z3[t]) == st, 0.0, abs(z3[t])) if valid[t] else np.zeros(2)
    cost[0] = obs(0)
    for t in range(1, T):
        sw = 0.0 if (not valid[t] or not valid[t - 1] or min(m[t], m[t - 1]) < SWITCH_MAX) else SWITCH_COST
        for k in range(2):
            c_same, c_sw = cost[t - 1, k], cost[t - 1, 1 - k] + sw
            back[t, k] = k if c_same <= c_sw else 1 - k
            cost[t, k] = min(c_same, c_sw) + obs(t)[k]
    s = np.zeros(T, int)
    s[-1] = int(np.argmin(cost[-1]))
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    return st[s]


def fix_arm_depth_sign(X, p2d):
    Y = X.copy()
    med, _ = ensemble_2d(p2d)
    coef = image_to_world(med, X)
    front, _ = facing_and_upright(X)
    report = {}
    flipped_any = np.zeros(len(X), bool)
    for name, a, b, moved in BONES:
        pm = np.linalg.norm(med[:, b, :2] - med[:, a, :2], axis=1) * np.abs(coef[:, 0])
        ok = (front < FRONT_MAX) & ~np.isnan(pm) & (np.nan_to_num(med[:, a, 3]) >= MIN_VIS) & (np.nan_to_num(med[:, b, 3]) >= MIN_VIS)
        Lref = np.nanpercentile(pm[ok], 95)
        m = np.sqrt(np.clip(1 - (np.nan_to_num(pm) / Lref) ** 2, 0, 1))
        v = Y[:, b] - Y[:, a]
        z3 = v[:, 2] / np.linalg.norm(v, axis=1)
        sign = _viterbi_sign(z3, m, ok)
        flip = ok & (np.sign(z3) != sign) & (np.abs(z3) > 0.05)
        idx0 = np.where(flip)[0]
        for run in (np.split(idx0, np.where(np.diff(idx0) > 1)[0] + 1) if len(idx0) else []):
            if len(run) > MAX_RUN:
                flip[run] = False
        for t in np.where(flip)[0]:
            dz = -2 * (Y[t, b, 2] - Y[t, a, 2])
            Y[t, moved, 2] += dz
        flipped_any |= flip
        idx = np.where(flip)[0]
        report[name] = dict(frames=idx.tolist(), n=int(flip.sum()), Lref_mm=round(float(Lref * 1000)))
    return Y, report, flipped_any


LR_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
           (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def extract_2d(video_path, out_path):
    import mediapipe as mp
    cap = cv2.VideoCapture(video_path)
    W, H, T = cap.get(3), cap.get(4), int(cap.get(7))
    pose = mp.solutions.pose
    seq = pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True, enable_segmentation=False,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
    sta = pose.Pose(static_image_mode=True, model_complexity=2)
    out = {k: np.full((T, 33, 4), np.nan) for k in ("video_mode", "static", "static_flip")}
    perm = list(range(33))
    for a, b in LR_SWAP:
        perm[a], perm[b] = b, a
    for f in range(T):
        ok, im = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for key, model, img, flip in (("video_mode", seq, rgb, False), ("static", sta, rgb, False),
                                      ("static_flip", sta, cv2.flip(rgb, 1), True)):
            r = model.process(img)
            if r.pose_landmarks:
                L = np.array([[(1 - l.x) * W if flip else l.x * W, l.y * H, l.z * W, l.visibility]
                              for l in r.pose_landmarks.landmark])
                out[key][f] = L[perm] if flip else L
    np.savez(out_path, width=W, height=H, **out)


OUT = os.path.join(ROOT, "data", "output", "2_xcross_arm_depth")


plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]


plt.rcParams["axes.unicode_minus"] = False


def load_pose2d():
    found = glob(os.path.join(ROOT, "data", "raw_keypoints", "*_pose2d.npz"))
    if not found:
        video = max(glob(os.path.join(ROOT, "data", "raw_videos", "*.mp4")), key=os.path.getmtime)
        name = os.path.splitext(os.path.basename(video))[0]
        extract_2d(video, os.path.join(ROOT, "data", "raw_keypoints", name + "_pose2d.npz"))
        found = glob(os.path.join(ROOT, "data", "raw_keypoints", "*_pose2d.npz"))
    return dict(np.load(found[0]))


def run_improve2(r1, p2d):
    x_cross, log, info = correct_xcross(r1["stage2"], r1["vis1"], p2d,
                                        load_keyframes(os.path.join(HERE, "manual_keyframes.csv")))
    depth, depth_report, _ = fix_arm_depth_sign(x_cross, p2d)
    x4, _, _ = step4_height(step3_smoothing(depth, FPS), r1["vis1"], FPS)
    return dict(xcross=x_cross, depth=depth, improve2=x4, xcross_log=log, xcross_info=info, depth_report=depth_report)


def plot(r1, r2):
    info = r2["xcross_info"]
    groups = []
    for a, b in info["segments"]:
        if groups and a - groups[-1][1] <= 6:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    before, after = step3_smoothing(r1["stage2"], FPS), step3_smoothing(r2["xcross"], FPS)
    fig, axs = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3.2), sharey=True)
    for ax, (a, b) in zip(np.atleast_1d(axs), groups):
        t = np.arange(max(0, a - 8), min(len(before), b + 9))
        ax.plot(t, _lateral(before, 15)[t], color="#c0392b", lw=1.5, label="개선 1")
        ax.plot(t, _lateral(after, 15)[t], color="#008300", lw=1.8, label="X자 복원")
        ax.plot(t, info["lat2d_l"][t], color="#333", lw=1, ls="--", label="2D 근거")
        kf = [k for k in info["keyframes"] if t[0] <= k <= t[-1]]
        ax.scatter(kf, info["lat2d_l"][kf], s=16, color="#000", zorder=5)
        ax.axhline(0, color="k", lw=0.6)
        ax.axvspan(a - 0.5, b + 0.5, color="#8fd18f", alpha=0.3, lw=0)
        ax.set_title(f"f{a}–{b}", fontsize=9)
        ax.set_ylim(-1.2, 1.5)
    np.atleast_1d(axs)[0].set_ylabel("왼손목 좌우 위치 (0 아래 = 교차)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_xcross_left_wrist.png"), dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True)
    t = np.arange(48, 96)
    for ax, (a, b, lab) in zip(axs, [(11, 13, "왼위팔"), (13, 15, "왼아래팔")]):
        for P, col, nm in [(after, "#c0392b", "깊이 보정 전"), (step3_smoothing(r2["depth"], FPS), "#008300", "깊이 보정 후")]:
            d = P[:, b] - P[:, a]
            ax.plot(t, (d[:, 2] / np.linalg.norm(d, axis=1))[t], color=col, lw=1.6, marker="o", ms=3, label=nm)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel(f"{lab} 깊이 성분\n(− 카메라 쪽 / + 몸 뒤)")
        ax.set_ylim(-1.1, 1.1)
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_arm_depth_sign_f48-95.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    r1 = run_improve1(find_npz())
    r2 = run_improve2(r1, load_pose2d())
    save(r2["improve2"], "improve2_xcross_arm_depth", "4_Improve2_XCross_ArmDepth", out=OUT)
    pd.DataFrame(r2["xcross_log"]).to_csv(os.path.join(OUT, "xcross_corrected_frames.csv"), index=False, encoding="utf-8-sig")
    lc = np.where(r2["xcross_info"]["low_conf"])[0]
    pd.DataFrame(dict(frame=lc, reason="왼손목이 가려져 위치 판단 불가 → 보정하지 않음")).to_csv(
        os.path.join(OUT, "xcross_low_confidence_frames.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(bone=k, flipped_frames=v["n"], frames=" ".join(map(str, v["frames"])))
                  for k, v in r2["depth_report"].items()]).to_csv(
        os.path.join(OUT, "arm_depth_flipped_frames.csv"), index=False, encoding="utf-8-sig")
    plot(r1, r2)
