"""비교 실험 (보고서 Post-processing · Quantitative Evaluation 근거).

모든 실험은 같은 입력(교수님 p1 의 Raw NPZ)과 같은 평가 기준(Raw 로 정한 임계값, 골반 중심 좌표)을 쓴다.
  E1  스무딩 필터 비교: Moving Average / Savitzky–Golay / Butterworth (차단 주파수별)
  E2  중간 단계 1 단계별 제외(ablation)와 처리 순서(스무딩 먼저 vs 좌우 교정 먼저)
  E3  바닥 높이: 교수님 방식 vs 접촉 기반 바닥 (데이터 기준 + Unity 캐릭터 재현 기준)
  E4  최종 단계 제약별 제외(ablation): 2D 정렬 / 대칭 / 손 위치 / Unity 캐릭터 맞춤
  E5  뼈 길이 정규화(각 팔·다리 뼈를 중앙값 길이로 고정) 시험
결과: data/output/experiments/E1~E5_*.csv
실행: python scripts/final/experiments.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p1_2_post_processing import create_height_corrected_target  # noqa: E402
from scripts.intermediate.step1_temporal_fix import (FINAL_CONFIG, FPS, correct_lr_label_swaps,  # noqa: E402
                                                     detect_and_interpolate_outliers, detect_foot_contacts, find_npz,
                                                     fix_torso_flips, run_improve1, smooth_motion, step1_lr_fix,
                                                     step3_smoothing, step4_height)
from scripts.intermediate.step2_arm_fix import ensemble_2d, load_pose2d, run_improve2  # noqa: E402
from scripts.final import final_unity_fit as F  # noqa: E402
from scripts.final.evaluate import hip_centered, quality, unity_metrics  # noqa: E402

OUT = os.path.join(ROOT, "data", "output", "experiments")
HAND_EVENTS = [(209, 16), (308, 15), (451, 16), (560, 15), (632, 16), (634, 16)]   # 영상에서 확인한 빠른 손동작
LIMB_JOINTS = [13, 14, 15, 16, 25, 26, 27, 28]


def preservation(P, ref):
    """ref 대비 손동작 피크 속도·변위, 팔다리 움직임 범위 유지율(%) 와 최대 시간 지연(프레임)."""
    H, R = hip_centered(P) * 1000, hip_centered(ref) * 1000
    sp = lambda X, j: np.linalg.norm(np.diff(X[:, j], axis=0), axis=1)  # noqa: E731
    speed, lag = [], []
    for f, j in HAND_EVENTS:
        a, b = sp(H, j)[f - 8:f + 8], sp(R, j)[f - 8:f + 8]
        speed.append(a.max() / b.max() * 100)
        cc = [np.dot(np.roll(a, k), b) for k in range(-3, 4)]
        lag.append(abs(int(np.argmax(cc)) - 3))
    rng = lambda X: np.linalg.norm(np.percentile(X[:, LIMB_JOINTS], 95, 0) - np.percentile(X[:, LIMB_JOINTS], 5, 0), axis=1)  # noqa: E731
    rom = rng(H) / rng(R) * 100
    return dict(hand_speed_min=min(speed), hand_speed_mean=float(np.mean(speed)), lag_max=max(lag),
                rom_mean=float(rom.mean()), rom_min=float(rom.min()))


def behind_waist(P, C):
    S = F.simulate(P, C)
    n = 0
    for t in range(len(P)):
        for s in "LR":
            q = [S["rot"][t].T @ (S[s][k][t] - S["hip"][t]) for k in ("wrist", "handend")]
            if q[0][1] < C["shoulder_y"] - C["hips_y"] and min(q[0][2], q[1][2]) < 0:
                n += 1
                break
    return n


def normalize_bone_lengths(X):
    """팔·다리 뼈를 영상 전체 중앙값 길이로 맞춤 (방향 유지, 자식 관절은 함께 이동)."""
    Y = X.copy()
    chains = [(11, 13, [13, 15, 17, 19, 21]), (13, 15, [15, 17, 19, 21]), (12, 14, [14, 16, 18, 20, 22]),
              (14, 16, [16, 18, 20, 22]), (23, 25, [25, 27, 29, 31]), (25, 27, [27, 29, 31]),
              (24, 26, [26, 28, 30, 32]), (26, 28, [28, 30, 32])]
    for a, b, moved in chains:
        L = np.median(np.linalg.norm(X[:, b] - X[:, a], axis=1))
        v = Y[:, b] - Y[:, a]
        d = v / np.linalg.norm(v, axis=1, keepdims=True) * L - v
        Y[:, moved] += d[:, None]
    return Y


def run_final_variant(r1, r2, p2d, skip=()):
    C = F.load_character()
    pitch = np.degrees(np.arcsin((C["clear"]["ankle"] - C["clear"]["toebase"]) / C["L"]["foot"]))
    sk = [f for x in (d["frame"] for d in r2["xcross_log"]) for f in range(x - 2, x + 3) if 0 <= f < len(r1["raw"])]
    x = r2["depth"]
    if "align2d" not in skip:
        x, _ = F.align_arms_to_2d(x, p2d, skip_frames=sk)
    if "mirror" not in skip:
        x, _ = F.mirror_left_arm(x, F.SYM_RANGES)
    if "hands" not in skip:
        x, _ = F.keep_hands_in_front(x)
    x = step3_smoothing(x, FPS)
    if "hands" not in skip:
        x, _ = F.avoid_leg_penetration(x)
    if "rig" not in skip:
        for _ in range(4):
            x, _ = F.push_arms_out(x, C)
    if "hands" not in skip:
        x, _ = F.keep_hands_in_front(x)
    contact, _ = detect_foot_contacts(x, r1["vis1"], FPS)
    if "rig" in skip:
        return step4_height(x, r1["vis1"], FPS)[0]
    x = F.hands_in_front_rigid(x, C)
    x = F.limit_flat_foot_pitch(x, contact, pitch)
    x, _, _ = F.fit_height(x, contact, C, FPS)
    x, _ = F.plant_both_feet(x, contact, C)
    return F.ensure_no_penetration(x, C)


def main():
    os.makedirs(OUT, exist_ok=True)
    r1 = run_improve1(find_npz())
    p2d = load_pose2d()
    r2 = run_improve2(r1, p2d)
    raw, vis, v1 = r1["raw"], r1["vis"], r1["vis1"]
    acc = np.linalg.norm(np.diff(hip_centered(raw) * 1000, 2, axis=0), axis=2)
    med = np.median(acc, 0)
    ref = (med, 1.4826 * np.median(np.abs(acc - med), 0) + 1e-6)
    C = F.load_character()
    med2d, _ = ensemble_2d(p2d)
    reliable = np.nanmin(med2d[:, 11:17, 3], axis=1) >= 0.6
    q = lambda P: quality(P, ref)  # noqa: E731

    # E1 smoothing filters (input: after L/R + Hampel + torso-flip, i.e. stage 2)
    X2 = r1["stage2"]
    cands = [("None", None, {})] + [(f"MA w={w}", "ma", dict(window=w)) for w in (3, 5, 7)] + \
            [(f"SG w={w}, p={p}", "sg", dict(window=w, polyorder=p)) for w, p in ((7, 2), (11, 2), (15, 3))] + \
            [(f"BW {c} Hz", "bw", dict(cutoff=c, order=4)) for c in (6, 8, 10, 12, 14)]
    rows = []
    for name, m, kw in cands:
        Y = X2 if m is None else smooth_motion(X2, m, FPS, kw, None, [], 9)
        rows.append(dict(filter=name, **q(Y), **preservation(Y, X2)))
    pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "E1_smoothing_filters.csv"), index=False)

    # E2 ablation / order inside intermediate step 1 (metrics before height; height does not change hip-centred values)
    c = FINAL_CONFIG

    def chain(X, lr=True, hampel=True, torso=True, smooth=True, smooth_first=False):
        V = vis.copy()
        if smooth_first:
            X = step3_smoothing(X, FPS)
        unc = []
        if lr:
            X, V, _, unc = step1_lr_fix(X, V)
        if hampel:
            X, _, _ = detect_and_interpolate_outliers(X, V, set(unc), c["outlier"]["params"])
        if torso:
            X, _ = fix_torso_flips(X, c["outlier"]["torso_flip"])
        if smooth and not smooth_first:
            X = step3_smoothing(X, FPS)
        return X
    variants = [("Raw", raw), ("Full intermediate step 1", chain(raw)), ("− L/R label correction", chain(raw, lr=False)),
                ("− Hampel outliers", chain(raw, hampel=False)), ("− torso-flip interpolation", chain(raw, torso=False)),
                ("− smoothing", chain(raw, smooth=False)), ("smoothing before L/R fix", chain(raw, smooth_first=True))]
    pd.DataFrame([dict(variant=n, **q(P), **preservation(P, raw)) for n, P in variants]).round(2).to_csv(
        os.path.join(OUT, "E2_step1_ablation_order.csv"), index=False)

    # E3 floor
    X3 = step3_smoothing(X2, FPS)
    floors = [("Professor per-frame floor", create_height_corrected_target(X3)), ("Contact-based floor", step4_height(X3, v1, FPS)[0]),
              ("Final (Unity rig fit)", np.load(os.path.join(ROOT, "data", "output", "final", "final.npy")))]
    rows = []
    for n, P in floors:
        hip = (P[:, 23, 1] + P[:, 24, 1]) / 2 * 1000
        from scipy.signal import savgol_filter
        u = unity_metrics(P, C, vis, med2d, reliable)
        rows.append(dict(method=n, pelvis_y_jitter_mm=float(np.sqrt(((hip - savgol_filter(hip, 7, 2)) ** 2).mean())),
                         data_penetration_frames_gt5mm=int((P[..., 1].min(1) < -0.005).sum()),
                         jump_f262_pelvis_change_mm=float(hip[262] - hip[248:256].mean()),
                         unity_foot_penetration_frames=u["unity_foot_penetration_frames"],
                         unity_planted_foot_gap_median_cm=u["unity_planted_foot_gap_median_cm"]))
    pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "E3_floor_methods.csv"), index=False)

    # E4 final-stage constraint ablation
    rows = []
    for n, sk in [("Final (all)", ()), ("− 2D arm alignment (⑦)", ("align2d",)), ("− symmetric arms (⑧)", ("mirror",)),
                  ("− hand / leg limits (⑨)", ("hands",)), ("− Unity rig fitting (⑩)", ("rig",))]:
        P = run_final_variant(r1, r2, p2d, sk)
        rows.append(dict(variant=n, **q(P), **unity_metrics(P, C, vis, med2d, reliable), behind_waist_frames=behind_waist(P, C),
                         **preservation(P, raw)))
    pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "E4_final_ablation.csv"), index=False)

    # E5 bone-length normalisation
    fin = np.load(os.path.join(ROOT, "data", "output", "final", "final.npy"))
    rows = []
    for n, P in [("Final", fin), ("Final + bone-length normalisation", normalize_bone_lengths(fin))]:
        rows.append(dict(variant=n, **q(P), **unity_metrics(P, C, vis, med2d, reliable), **preservation(P, raw)))
    pd.DataFrame(rows).round(2).to_csv(os.path.join(OUT, "E5_bone_length.csv"), index=False)


if __name__ == "__main__":
    main()
