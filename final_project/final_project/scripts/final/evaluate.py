"""단계별 비교 평가: Raw / 교수님 Baseline / 개선 1 / 개선 2 / 최종.

데이터 품질은 골반 중심 좌표에서 Raw 기준 통계로 비교하고, Unity 결과는 Ch35 캐릭터 배치를 재현해 비교한다.
결과: data/output/0_problem_analysis/fig_raw_problems.png
      data/output/final/comparison.csv, fig_comparison.png, fig_unity_foot_clearance.png, comparison_video.mp4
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
from scipy.signal import savgol_filter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.intermediate.step1_temporal_fix import detect_foot_contacts, find_npz, load_visibility  # noqa: E402
from scripts.intermediate.step2_arm_fix import ensemble_2d, load_pose2d  # noqa: E402
from scripts.final.final_unity_fit import foot_clearance, inside_torso, load_character, simulate  # noqa: E402

OUT = os.path.join(ROOT, "data", "output")
VERSIONS = [("Raw", "1_temporal_postprocess/raw.npy"),
            ("Professor Baseline", "1_temporal_postprocess/professor_baseline.npy"),
            ("Improve 1 Temporal", "1_temporal_postprocess/improve1_temporal.npy"),
            ("Improve 2 XCross+ArmDepth", "2_xcross_arm_depth/improve2_xcross_arm_depth.npy"),
            ("Final", "final/final.npy")]
COLORS = ["#2a78d6", "#eb6834", "#6250d6", "#9a59b5", "#008300"]
ARM_BONES = [("R", 12, 14, "shoulder", "elbow"), ("R", 14, 16, "elbow", "wrist"),
             ("L", 11, 13, "shoulder", "elbow"), ("L", 13, 15, "elbow", "wrist")]
plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def hip_centered(P):
    return P - ((P[:, 23] + P[:, 24]) / 2)[:, None]


def shoulder_yaw_jumps(P):
    r = P[:, 12] - P[:, 11]
    yaw = np.degrees(np.arctan2(r[:, 2], r[:, 0]))
    return np.abs((np.diff(yaw) + 180) % 360 - 180)


def quality(P, ref):
    """ref: Raw 의 관절별 2차 차분 중앙값·MAD (모든 버전 같은 기준)"""
    H = hip_centered(P) * 1000
    jitter = np.sqrt(((H - savgol_filter(H, 7, 2, axis=0)) ** 2).sum(2).mean(0))
    acc = np.linalg.norm(np.diff(H, 2, axis=0), axis=2)
    z = (acc - ref[0]) / ref[1]
    bones = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
    cv = [np.std(np.linalg.norm(P[:, b] - P[:, a], axis=1)) / np.mean(np.linalg.norm(P[:, b] - P[:, a], axis=1)) * 100
          for a, b in bones]
    return dict(jitter_mm=np.median(jitter), acc_rms_mm=np.sqrt((acc ** 2).mean()), spikes=int(((z > 8) & (acc > 20)).sum()),
                shoulder_flips=int((shoulder_yaw_jumps(P) > 60).sum()), bone_cv_pct=np.median(cv))


def unity_metrics(P, C, vis, med2d, reliable):
    S = simulate(P, C)
    clr = foot_clearance(S, C)
    contact, _ = detect_foot_contacts(P, vis, 30.0)
    planted = clr[contact] / 4 * 100
    torso = sum(any(inside_torso(S, C, t, S[s][k][t]) for s in "LR" for k in ("elbow", "wrist", "handend"))
                for t in range(len(P)))
    err = []
    for s, a, b, ka, kb in ARM_BONES:
        v2 = (med2d[:, b, :2] - med2d[:, a, :2]) * [1, -1]
        vu = S[s][kb] - S[s][ka]
        d = np.degrees(np.arctan2(vu[:, 1], -vu[:, 0]) - np.arctan2(v2[:, 1], v2[:, 0]))
        err.append(np.abs((d + 180) % 360 - 180)[reliable])
    return dict(unity_foot_penetration_frames=int((clr.min(1) < -0.02).sum()),
                unity_foot_penetration_max_cm=max(0.0, -clr.min() / 4 * 100),
                unity_planted_foot_gap_median_cm=float(np.median(planted)),
                unity_arm_in_torso_frames=int(torso),
                arm_angle_error_vs_2d_deg=float(np.median(np.concatenate(err))))


def raw_problem_figure(raw, ref):
    os.makedirs(os.path.join(OUT, "0_problem_analysis"), exist_ok=True)
    H = hip_centered(raw) * 1000
    acc = np.linalg.norm(np.diff(H, 2, axis=0), axis=2)
    spike = ((acc - ref[0]) / ref[1] > 8) & (acc > 20)
    flips = np.where(shoulder_yaw_jumps(raw) > 60)[0] + 1
    jitter = np.sqrt(((H - savgol_filter(H, 7, 2, axis=0)) ** 2).sum(2).mean(0))
    fig, axs = plt.subplots(2, 1, figsize=(13, 6))
    axs[0].plot(np.arange(1, len(acc) + 1), acc.max(1), color="#2a78d6", lw=0.8, label="프레임별 최대 관절 가속도")
    axs[0].scatter(np.where(spike.any(1))[0] + 1, acc.max(1)[spike.any(1)], s=6, color="#c0392b", label="순간 튐 후보")
    for f in flips:
        axs[0].axvline(f, color="#eb6834", lw=0.8, alpha=0.7)
    axs[0].set_ylabel("mm/frame²")
    axs[0].set_title("Raw 문제: 순간 튐(빨강 점), 좌우 뒤집힘으로 몸통이 60° 이상 도는 프레임(주황 선)")
    axs[0].legend(fontsize=8)
    axs[1].bar(np.arange(33), jitter, color="#2a78d6")
    axs[1].set_xlabel("MediaPipe 관절 번호 (11–22 팔·손, 23–32 다리·발)")
    axs[1].set_ylabel("떨림 RMS [mm]")
    axs[1].set_title("Raw 관절별 떨림")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "0_problem_analysis", "fig_raw_problems.png"), dpi=200)
    plt.close(fig)


def comparison_video(motions, C, path, step=1):
    videos = glob(os.path.join(ROOT, "data", "raw_videos", "*.mp4"))
    if not videos:   # 원본 영상은 GitHub 에 올리지 않음 → p1 을 실행해 받은 경우에만 비교 영상 생성
        print("원본 영상 없음: 비교 영상은 건너뜀 (python scripts/p1_create_raw_keypoints.py 로 받을 수 있음)")
        return
    video = max(videos, key=os.path.getmtime)
    cap = cv2.VideoCapture(video)
    sims = [simulate(P, C) for P in motions.values()]
    names = list(motions)
    vw = None
    for t in range(0, len(next(iter(motions.values()))), step):
        ok, im = cap.read()
        if not ok:
            break
        h = 360
        tiles = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))]
        for nm, S in zip(names, sims):
            c = np.full((h, 260, 3), 255, np.uint8)
            hip = S["hip"][t]
            q = lambda p: (int(130 - (p[0] - hip[0]) * 30), int(170 - (p[1] - hip[1]) * 30))  # noqa: E731
            cv2.line(c, (0, q(np.array([0, 0, 0]))[1]), (260, q(np.array([0, 0, 0]))[1]), (180, 180, 180), 1)
            for s, col in (("L", (214, 120, 42)), ("R", (52, 104, 235))):
                for a, b in (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "handend"), ("ankle", "toebase"), ("toebase", "toeend")):
                    cv2.line(c, q(S[s][a][t]), q(S[s][b][t]), col, 3)
            cv2.line(c, q(S["L"]["shoulder"][t]), q(S["R"]["shoulder"][t]), (120, 120, 120), 3)
            cv2.putText(c, nm, (6, 20), 0, 0.5, (0, 0, 0), 1)
            tiles.append(c)
        frame = np.hstack(tiles)
        cv2.putText(frame, f"f{t}", (6, 24), 0, 0.7, (0, 0, 255), 2)
        if vw is None:
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (frame.shape[1], frame.shape[0]))
        vw.write(frame)
    vw.release()


if __name__ == "__main__":
    motions = {nm: np.load(os.path.join(OUT, p)) for nm, p in VERSIONS}
    raw = motions["Raw"]
    acc_raw = np.linalg.norm(np.diff(hip_centered(raw) * 1000, 2, axis=0), axis=2)
    med = np.median(acc_raw, 0)
    ref = (med, 1.4826 * np.median(np.abs(acc_raw - med), 0) + 1e-6)
    vis = load_visibility(find_npz(), len(raw))
    C = load_character()
    med2d, _ = ensemble_2d(load_pose2d())
    reliable = np.nanmin(med2d[:, 11:17, 3], axis=1) >= 0.6
    rows = [dict(version=nm, **quality(P, ref), **unity_metrics(P, C, vis, med2d, reliable)) for nm, P in motions.items()]
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(OUT, "final", "comparison.csv"), index=False, encoding="utf-8-sig")
    print(df.T.to_string())

    raw_problem_figure(raw, ref)
    keys = [("spikes", "순간 튐 후보 수"), ("jitter_mm", "떨림 중앙값 [mm]"), ("shoulder_flips", "몸통 60° 이상 회전 프레임"),
            ("unity_foot_penetration_frames", "Unity 발 바닥 관통 프레임"), ("unity_arm_in_torso_frames", "Unity 팔 몸통 관통 프레임"),
            ("arm_angle_error_vs_2d_deg", "Unity 팔 각도 오차 vs 원본 2D [°]")]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (k, title) in zip(axs.ravel(), keys):
        ax.bar(range(len(df)), df[k], color=COLORS)
        ax.set_xticks(range(len(df)), [v.replace(" ", "\n", 1) for v in df.version], fontsize=7)
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(df[k]):
            ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "final", "fig_comparison.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 3.4))
    for (nm, P), col in zip(motions.items(), COLORS):
        if nm in ("Professor Baseline", "Improve 1 Temporal", "Final"):
            ax.plot(foot_clearance(simulate(P, C), C).min(1) / 4 * 100, color=col, lw=1, label=nm)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-30, 40)
    ax.set_xlabel("frame")
    ax.set_ylabel("Unity 캐릭터 발–바닥 여유 [cm]\n(0 아래 = 관통)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "final", "fig_unity_foot_clearance.png"), dpi=200)
    plt.close(fig)

    comparison_video({"Raw": raw, "Professor Baseline": motions["Professor Baseline"], "Final": motions["Final"]}, C,
                     os.path.join(OUT, "final", "comparison_video.mp4"))
