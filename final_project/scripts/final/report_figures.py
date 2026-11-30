"""보고서용 영문 그림 (기존 결과 .npy 만 읽음, 결과 값은 바꾸지 않음).

비교 대상: Raw(보조) / Professor's Baseline / My Implementation(= 개선 2) / Final Implementation
python scripts/final/report_figures.py          # 그래프 3장 → data/output/visualization/report_*.png
python scripts/final/report_figures.py --viser  # 같은 프레임 Viser 캡처 (브라우저에서 http://localhost:8080 을 열어 둔 상태)
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.final.evaluate import hip_centered, shoulder_yaw_jumps  # noqa: E402
from scripts.final.final_unity_fit import foot_clearance, load_character, simulate  # noqa: E402

O = os.path.join(ROOT, "data", "output")
OUT = os.path.join(O, "visualization")
V = {"Raw": "1_temporal_postprocess/raw.npy", "Professor's Baseline": "1_temporal_postprocess/professor_baseline.npy",
     "My Implementation": "2_xcross_arm_depth/improve2_xcross_arm_depth.npy", "Final Implementation": "final/final.npy"}
COL = {"Raw": "#9aa0a6", "Professor's Baseline": "#e07a3f", "My Implementation": "#006cb8", "Final Implementation": "#2a9d8f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load():
    return {k: np.load(os.path.join(O, v)) for k, v in V.items()}


def raw_problems(M):
    raw = M["Raw"]
    H = hip_centered(raw) * 1000
    acc = np.linalg.norm(np.diff(H, 2, axis=0), axis=2)
    med = np.median(acc, 0)
    mad = 1.4826 * np.median(np.abs(acc - med), 0) + 1e-6
    spike = ((acc - med) / mad > 8) & (acc > 20)
    flips = np.where(shoulder_yaw_jumps(raw) > 60)[0] + 1
    jitter = np.sqrt(((H - savgol_filter(H, 7, 2, axis=0)) ** 2).sum(2).mean(0))
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    t = np.arange(1, len(acc) + 1)
    axs[0].plot(t, acc.max(1), color="#006cb8", lw=0.7, label="max joint acceleration per frame")
    axs[0].scatter(t[spike.any(1)], acc.max(1)[spike.any(1)], s=8, color="#c0392b", zorder=3,
                   label=f"spike candidates ({int(spike.sum())} joint-frames)")
    for i, f in enumerate(flips):
        axs[0].axvline(f, color="#e07a3f", lw=0.9, alpha=0.8, label=f"torso flip > 60°/frame ({len(flips)})" if i == 0 else None)
    axs[0].set(xlabel="frame", ylabel="mm / frame²", title="Raw: spikes and left/right flips over time")
    axs[0].legend(fontsize=9, loc="upper left", frameon=False)
    groups = [("Head", range(0, 11)), ("Shoulders\n/ hips", [11, 12, 23, 24]), ("Elbows\n/ knees", [13, 14, 25, 26]),
              ("Wrists\n/ ankles", [15, 16, 27, 28]), ("Hands\n/ feet", [17, 18, 19, 20, 21, 22, 29, 30, 31, 32])]
    vals = [np.median(jitter[list(g)]) for _, g in groups]
    b = axs[1].bar([g for g, _ in groups], vals, color="#006cb8", width=0.6)
    axs[1].bar_label(b, fmt="%.1f", fontsize=9)
    axs[1].set(ylabel="jitter, mm (SG 7/2 residual)", title="Raw jitter by joint group")
    axs[1].tick_params(axis="x", labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "report_raw_problems.png"), dpi=200)
    plt.close(fig)


def my_implementation(M):
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for k in ("Professor's Baseline", "My Implementation"):
        axs[0].plot(np.arange(1, len(M[k])), shoulder_yaw_jumps(M[k]), color=COL[k], lw=0.8, label=k)
    axs[0].axhline(60, color="k", ls="--", lw=0.8)
    axs[0].set(xlabel="frame", ylabel="°/frame", title="Shoulder-line turn per frame")
    t = np.arange(560, 595)
    for k in ("Professor's Baseline", "My Implementation"):
        H = hip_centered(M[k])
        axs[1].plot(t, H[t, 15, 0] * 1000, color=COL[k], lw=1.6, marker="o", ms=3, label=k)
    axs[1].set(xlabel="frame", ylabel="left wrist x, mm (hip-centred)", title="Occluded-hand spike at f577")
    t = np.arange(236, 291)
    for k in ("Professor's Baseline", "My Implementation"):
        P = M[k]
        axs[2].plot(t, (P[t, 23, 1] + P[t, 24, 1]) / 2 * 1000, color=COL[k], lw=1.6, label=k)
    axs[2].axvline(262, color="#666", ls=":", lw=1)
    axs[2].set(xlabel="frame", ylabel="pelvis height, mm", title="Pelvis height around the jump (f262)")
    for ax in axs:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "report_my_implementation.png"), dpi=200)
    plt.close(fig)


def final_unity(M):
    C = load_character()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k in ("Professor's Baseline", "My Implementation", "Final Implementation"):
        clr = foot_clearance(simulate(M[k], C), C).min(1) / 4 * 100
        ax.plot(np.arange(len(clr)), clr, color=COL[k], lw=0.9 if k != "Final Implementation" else 1.4,
                label=f"{k}  ({int((clr < -0.5).sum())} frames below floor)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="frame", ylabel="lowest foot above floor, cm",
           title="Simulated Ch35 character (Python, not a Unity run)")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "report_final_unity_sim.png"), dpi=200)
    plt.close(fig)


def viser_snapshots(M, frames=(49, 262, 470, 577)):
    import imageio
    from utils.viser_test import PoseViser
    vis = PoseViser(fps=30)
    s = vis.server
    s.scene.set_up_direction("+y")
    print(f"브라우저에서 http://localhost:{s.get_port()} 를 열면 캡처를 시작합니다")
    while not s.get_clients():
        time.sleep(0.5)
    time.sleep(2)
    c = list(s.get_clients().values())[0]
    for f in frames:
        for k in ("Raw", "Professor's Baseline", "My Implementation", "Final Implementation"):
            p = M[k][f].copy()
            if k == "Raw":
                p[:, 1] -= p[:, 1].min()   # 표시용: 골반 원점인 Raw 를 바닥 위에 (데이터 변경 아님)
            vis._update_frame(p)
            cx = float(p[:, 0].mean())
            c.camera.position = (cx, 0.9, -1.45)
            c.camera.look_at = (cx, 0.8, 0.0)
            c.camera.up_direction = (0, 1, 0)
            time.sleep(1.2)
            name = k.split("'")[0].split()[0].lower()
            imageio.imwrite(os.path.join(OUT, f"viser_single_f{f}_{name}.png"), c.get_render(height=720, width=560))
            print("saved", f, k)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    M = load()
    if "--viser" in sys.argv:
        viser_snapshots(M)
    else:
        raw_problems(M)
        my_implementation(M)
        final_unity(M)
