"""[중간 단계 1] 시간축 후처리 — 교수님 p1 결과(Raw) 다음에 실행.

① 좌우 라벨 교정 (그룹별 Viterbi)          correct_lr_label_swaps
② 순간 튐 보간 (Hampel) + 몸통 뒤집힘 보간   detect_and_interpolate_outliers, fix_torso_flips
③ Butterworth 12 Hz zero-phase 스무딩      smooth_motion
④ 접지 기반 바닥 높이 보정                  height_contact_floor

실행 (final_project 폴더):  python scripts/intermediate/step1_temporal_fix.py
결과: data/output/1_temporal_postprocess/, data/output/unity_csv/1_Raw, 2_Professor_Baseline, 3_Improve1_Temporal.csv
"""
import os
import sys
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

from scripts.p1_2_post_processing import create_height_corrected_target, export_unity_csv, load_raw_keypoints  # noqa: E402


LR_PAIRS = [
    (1, 4), (2, 5), (3, 6),
    (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28),
    (29, 30), (31, 32),
]
LR_GROUPS = {
    "face":  [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "torso": [(11, 12), (23, 24)],
    "arms":  [(13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs":  [(25, 26), (27, 28), (29, 30), (31, 32)],
}
FLIP_PARAMS = dict(
    swap_penalty_mm=30.0,
    max_seg_frames=15,
    improve_ratio=0.7,
    yaw_jump_deg=60.0,
    twist_max_deg=100.0,
    root_bone_dev_max=0.4,
)
ROOT_BONES = [(11, 13), (12, 14), (23, 25), (24, 26)]


def lr_permutation(pairs):
    """좌우 쌍을 맞바꾸는 33-길이 인덱스 배열."""
    perm = np.arange(33)
    for l, r in pairs:
        perm[l], perm[r] = r, l
    return perm


def swap_lr_labels(arr, frames, pairs):
    """arr: (T,33,...) 좌표 또는 (T,33) visibility. 지정 프레임에서 좌우 쌍을 교환한 복사본."""
    out = arr.copy()
    perm = lr_permutation(pairs)
    frames = np.asarray(list(frames), dtype=int)
    if len(frames):
        out[frames] = arr[frames][:, perm]
    return out


def _yaw_deg(seq, l, r):
    v = seq[:, r] - seq[:, l]
    return np.degrees(np.arctan2(v[:, 2], v[:, 0]))


def _ang_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def _viterbi_lr_states(seq_mm, pairs, penalty_per_frame):
    """그룹별 2-상태(0=원래 라벨, 1=교환) 최소 비용 경로."""
    idx = np.array([j for p in pairs for j in p])
    part = lr_permutation(pairs)[idx]
    X = seq_mm[:, idx]
    Xs = seq_mm[:, part]
    d_same = np.linalg.norm(X[1:] - X[:-1], axis=2).sum(1)
    d_cross = np.linalg.norm(Xs[1:] - X[:-1], axis=2).sum(1)
    T = seq_mm.shape[0]
    cost = np.zeros((T, 2))
    back = np.zeros((T, 2), dtype=int)
    cost[0] = [0.0, penalty_per_frame]
    for t in range(1, T):
        for s in (0, 1):
            stay = cost[t - 1, s] + d_same[t - 1]
            move = cost[t - 1, 1 - s] + d_cross[t - 1]
            back[t, s] = s if stay <= move else 1 - s
            cost[t, s] = min(stay, move) + (penalty_per_frame if s else 0.0)
    states = np.zeros(T, dtype=int)
    states[-1] = int(np.argmin(cost[-1]))
    for t in range(T - 1, 0, -1):
        states[t - 1] = back[t, states[t]]
    return states, d_same, d_cross


def _runs(mask):
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def correct_lr_label_swaps(raw_seq, visibility=None, params=None, whole_body_recheck=False):
    """순간적인 좌우 라벨 뒤바뀜을 찾아, 근거가 충분한 구간만 교환한다."""
    P = dict(FLIP_PARAMS, **(params or {}))
    seq = np.asarray(raw_seq, dtype=np.float64)
    T = seq.shape[0]
    vis = None if visibility is None else np.asarray(visibility, dtype=np.float64)
    mm = seq * 1000.0


    _bl = np.stack([np.linalg.norm(mm[:, i] - mm[:, j], axis=1) for i, j in ROOT_BONES], 1)
    _med = np.median(_bl, axis=0)
    pair_mean = np.array([(_med[0] + _med[1]) / 2] * 2 + [(_med[2] + _med[3]) / 2] * 2)

    def root_dev(x):
        bl = np.stack([np.linalg.norm(x[:, i] - x[:, j], axis=1) for i, j in ROOT_BONES], 1)
        return float(np.abs(bl / pair_mean - 1).max())


    typical = {}

    def seg_metrics(g, a, b):
        pairs = LR_GROUPS[g]
        idx = np.array([j for p in pairs for j in p])
        part = lr_permutation(pairs)[idx]
        L = b - a + 1
        pre, nxt = a - 1, b + 1
        has_pre, has_nxt = pre >= 0, nxt < T
        tt = np.arange(a, b + 1)
        if has_pre and has_nxt:
            w = ((tt - pre) / (nxt - pre))[:, None, None]
            ref = mm[pre, idx][None] * (1 - w) + mm[nxt, idx][None] * w
        else:
            ref = np.repeat(mm[pre if has_pre else nxt, idx][None], L, axis=0)

        def bjump(t0, t1, swap1, swap0=False):
            x0 = mm[t0, part] if swap0 else mm[t0, idx]
            x1 = mm[t1, part] if swap1 else mm[t1, idx]
            return float(np.linalg.norm(x1 - x0, axis=1).mean())
        return dict(
            group=g, start_frame=a, end_frame=b, n_frames=L,
            e_orig_mm=float(np.linalg.norm(mm[a:b + 1][:, idx] - ref, axis=2).mean()),
            e_swap_mm=float(np.linalg.norm(mm[a:b + 1][:, part] - ref, axis=2).mean()),
            entry_jump_before_mm=bjump(pre, a, False) if has_pre else np.nan,
            entry_jump_after_mm=bjump(pre, a, True) if has_pre else np.nan,
            exit_jump_before_mm=bjump(b, nxt, False) if has_nxt else np.nan,
            exit_jump_after_mm=bjump(b, nxt, False, swap0=True) if has_nxt else np.nan,
            typical_step_mm=typical[g],
            mean_visibility=float(vis[a:b + 1][:, idx].mean()) if vis is not None else np.nan)

    cands = []
    for g, pairs in LR_GROUPS.items():
        n_j = 2 * len(pairs)
        states, d_same, _ = _viterbi_lr_states(mm, pairs, P["swap_penalty_mm"] * n_j)
        typical[g] = float(np.median(d_same) / n_j)
        for a, b in _runs(states == 1):
            cands.append(seg_metrics(g, a, b))


    cands.sort(key=lambda c: (c["start_frame"], c["group"]))
    events = []
    for c in cands:
        if c["group"] != "face" and events and events[-1][0]["group"] != "face" and\
                c["start_frame"] <= max(e["end_frame"] for e in events[-1]) + 1:
            events[-1].append(c)
        else:
            events.append([c])

    def apply(base, base_vis, members):
        s, v = base, base_vis
        for m in members:
            fr = range(m["start_frame"], m["end_frame"] + 1)
            s = swap_lr_labels(s, fr, LR_GROUPS[m["group"]])
            if v is not None:
                v = swap_lr_labels(v, fr, LR_GROUPS[m["group"]])
        return s, v

    def yaw_step_max(x, l, r):
        y = _yaw_deg(x, l, r)
        return float(_ang_diff(y[1:], y[:-1]).max())

    def evaluate(members):
        a = min(m["start_frame"] for m in members)
        b = max(m["end_frame"] for m in members)
        lo, hi = max(a - 1, 0), min(b + 1, T - 1)
        groups = sorted({m["group"] for m in members})
        reasons = []
        for m in members:
            tag = m["group"]
            if m["n_frames"] > P["max_seg_frames"]:
                reasons.append(f"{tag}: 구간 {m['n_frames']}프레임 > {P['max_seg_frames']} (실제 회전/전역 문제 가능)")
            if not m["e_swap_mm"] < P["improve_ratio"] * m["e_orig_mm"]:
                reasons.append(f"{tag}: 보간오차 개선 부족 {m['e_orig_mm']:.0f}→{m['e_swap_mm']:.0f}mm")
            if not np.isnan(m["entry_jump_before_mm"]) and not m["entry_jump_after_mm"] < m["entry_jump_before_mm"]:
                reasons.append(f"{tag}: 진입 경계 불연속 증가 {m['entry_jump_before_mm']:.0f}→{m['entry_jump_after_mm']:.0f}mm")
            if not np.isnan(m["exit_jump_before_mm"]) and not m["exit_jump_after_mm"] < m["exit_jump_before_mm"]:
                reasons.append(f"{tag}: 이탈 경계 불연속 증가 {m['exit_jump_before_mm']:.0f}→{m['exit_jump_after_mm']:.0f}mm")
        win = seq[lo:hi + 1]
        win_fix, _ = apply(win, None, [dict(m, start_frame=m["start_frame"] - lo, end_frame=m["end_frame"] - lo)
                                       for m in members])
        y = dict(sh_b=yaw_step_max(win, 11, 12), sh_a=yaw_step_max(win_fix, 11, 12),
                 hp_b=yaw_step_max(win, 23, 24), hp_a=yaw_step_max(win_fix, 23, 24),
                 tw_b=float(_ang_diff(_yaw_deg(win, 11, 12), _yaw_deg(win, 23, 24)).max()),
                 tw_a=float(_ang_diff(_yaw_deg(win_fix, 11, 12), _yaw_deg(win_fix, 23, 24)).max()))
        seg_o = mm[a:b + 1]
        seg_f = win_fix[a - lo:b - lo + 1] * 1000.0
        y["bone_b"], y["bone_a"] = root_dev(seg_o), root_dev(seg_f)
        if y["bone_a"] > P["root_bone_dev_max"] and y["bone_a"] > y["bone_b"]:
            reasons.append(f"팔/다리 뿌리 뼈 길이 편차 {100 * y['bone_b']:.0f}→{100 * y['bone_a']:.0f}% "
                           f"(반대편 어깨/골반에 연결된 것으로 판단)")
        if "torso" in groups:
            if not y["sh_a"] < P["yaw_jump_deg"]:
                reasons.append(f"교환 후에도 어깨 회전 {y['sh_a']:.0f}°/frame ≥ {P['yaw_jump_deg']:.0f}°")
            if y["hp_a"] > y["hp_b"] + 5:
                reasons.append(f"골반 방향 악화 {y['hp_b']:.0f}→{y['hp_a']:.0f}°/frame")
            if y["tw_a"] > P["twist_max_deg"] and y["tw_a"] > y["tw_b"]:
                reasons.append(f"어깨-골반 비틀림 {y['tw_b']:.0f}→{y['tw_a']:.0f}° (상하체 불일치)")
        return a, b, groups, reasons, y

    fixed, fixed_vis = seq.copy(), None if vis is None else vis.copy()
    rows = []
    for ev_id, members in enumerate(events):

        variants = [("group_ranges", members)]
        ua = min(m["start_frame"] for m in members)
        ub = max(m["end_frame"] for m in members)
        if len(members) > 1 and any((m["start_frame"], m["end_frame"]) != (ua, ub) for m in members):
            variants.append(("union_range", [seg_metrics(m["group"], ua, ub) for m in members]))
        results = [(name, mem, *evaluate(mem)) for name, mem in variants]
        passing = [r for r in results if not r[5]]
        name, mem, a, b, groups, reasons, y = (passing or sorted(results, key=lambda r: len(r[5])))[0]
        decision = "uncertain" if reasons else "corrected"
        if decision == "corrected":
            fixed, fixed_vis = apply(fixed, fixed_vis, mem)
        why = "; ".join(reasons) if reasons else (
            "위치 보간오차·경계 연속성·몸통 방향 모두 개선 ("
            + ", ".join(f"{m['group']} {m['e_orig_mm']:.0f}→{m['e_swap_mm']:.0f}mm" for m in mem)
            + f", 어깨 {y['sh_b']:.0f}→{y['sh_a']:.0f}°/frame)")
        tried = " | ".join(f"{r[0]}: {'통과' if not r[5] else '; '.join(r[5])}" for r in results)
        for m in mem:
            rows.append(dict({k: (round(v, 1) if isinstance(v, float) else v) for k, v in m.items()},
                             event_id=ev_id, event_start=a, event_end=b, event_groups="+".join(groups),
                             range_variant=name,
                             shoulder_yaw_step_before_deg=round(y["sh_b"], 1),
                             shoulder_yaw_step_after_deg=round(y["sh_a"], 1),
                             hip_yaw_step_before_deg=round(y["hp_b"], 1), hip_yaw_step_after_deg=round(y["hp_a"], 1),
                             twist_before_deg=round(y["tw_b"], 1), twist_after_deg=round(y["tw_a"], 1),
                             root_bone_dev_before_pct=round(100 * y["bone_b"], 1),
                             root_bone_dev_after_pct=round(100 * y["bone_a"], 1),
                             decision=decision, reason=why, variants_tried=tried))
    report = pd.DataFrame(rows)


    if whole_body_recheck and len(report):
        perm_all = lr_permutation(LR_PAIRS)
        body = np.arange(11, 33)
        for eid, g in report[report.decision == "uncertain"].groupby("event_id"):
            a, b = int(g.event_start.min()), int(g.event_end.max())
            pre, nxt = a - 1, b + 1
            if pre < 0 or nxt >= T:
                continue
            seg_o = fixed[a:b + 1]
            seg_s = seq[a:b + 1][:, perm_all] if np.array_equal(fixed[a:b + 1], seq[a:b + 1]) else None
            if seg_s is None:
                continue
            w = ((np.arange(a, b + 1) - pre) / (nxt - pre))[:, None, None]
            refp = fixed[pre][None] * (1 - w) + fixed[nxt][None] * w
            e_o = float(np.linalg.norm((seg_o - refp)[:, body], axis=2).mean() * 1000)
            e_s = float(np.linalg.norm((seg_s - refp)[:, body], axis=2).mean() * 1000)
            jb = lambda x0, x1: float(np.linalg.norm((x1 - x0)[body], axis=1).mean() * 1000)
            win_o = np.concatenate([fixed[pre:pre + 1], seg_o, fixed[nxt:nxt + 1]])
            win_s = np.concatenate([fixed[pre:pre + 1], seg_s, fixed[nxt:nxt + 1]])
            ys = lambda x, l, r: float(_ang_diff(_yaw_deg(x, l, r)[1:], _yaw_deg(x, l, r)[:-1]).max())
            tw = lambda x: float(_ang_diff(_yaw_deg(x, 11, 12), _yaw_deg(x, 23, 24)).max())
            rd_o, rd_s = root_dev(seg_o * 1000), root_dev(seg_s * 1000)
            checks = [e_s < P["improve_ratio"] * e_o,
                      jb(fixed[pre], seg_s[0]) < jb(fixed[pre], seg_o[0]),
                      jb(seg_s[-1], fixed[nxt]) < jb(seg_o[-1], fixed[nxt]),
                      ys(win_s, 11, 12) < P["yaw_jump_deg"],
                      ys(win_s, 23, 24) <= ys(win_o, 23, 24) + 5,
                      tw(seg_s) <= max(P["twist_max_deg"], tw(seg_o)),
                      rd_s <= max(P["root_bone_dev_max"], rd_o)]
            note = (f"전신 교환 재검사: 보간오차 {e_o:.0f}→{e_s:.0f}mm, 어깨 {ys(win_o, 11, 12):.0f}→{ys(win_s, 11, 12):.0f}°/frame, "
                    f"골반 {ys(win_o, 23, 24):.0f}→{ys(win_s, 23, 24):.0f}°/frame")
            if all(checks):
                fixed[a:b + 1] = seg_s
                if fixed_vis is not None:
                    fixed_vis[a:b + 1] = np.asarray(visibility)[a:b + 1][:, perm_all]
                report.loc[report.event_id == eid, "decision"] = "corrected_whole_body"
                report.loc[report.event_id == eid, "reason"] = note + " → 모든 기준 통과"
            else:
                report.loc[report.event_id == eid, "variants_tried"] = (
                    report.loc[report.event_id == eid, "variants_tried"].astype(str) + f" | whole_body: 실패 ({note})")
    return fixed, fixed_vis, report


OUTLIER_PARAMS = dict(
    half_window=3,
    n_sigma=5.0,
    max_run=3,
    min_excursion_mm=50.0,
    return_ratio=0.5,
    low_vis=0.5,
    occlusion_frames=15,
    protect_joints=(11, 12, 23, 24),
    chain_dev=0.3,
)
JOINT_NAMES_SHORT = {13: "왼아래팔", 14: "오른아래팔", 25: "왼정강이", 26: "오른정강이"}
OUTLIER_GROUPS = {
    "left_hand": [15, 17, 19, 21], "right_hand": [16, 18, 20, 22],
    "left_foot": [27, 29, 31], "right_foot": [28, 30, 32],
}


def detect_and_interpolate_outliers(seq, visibility=None, exclude_frames=None, params=None):
    """seq            : (T,33,3) m  (좌우 교정이 끝난 FlipFix 입력 권장)"""
    from scipy.ndimage import median_filter

    P = dict(OUTLIER_PARAMS, **(params or {}))
    seq = np.asarray(seq, dtype=np.float64)
    T = seq.shape[0]
    mm = seq * 1000.0
    excl = set(int(f) for f in (exclude_frames if exclude_frames is not None else []))
    w = 2 * int(P["half_window"]) + 1


    med = median_filter(mm, size=(w, 1, 1), mode="nearest")
    r = np.linalg.norm(mm - med, axis=2)
    sigma = np.maximum(1.4826 * np.median(r, axis=0), 1.0)
    flag = r > P["n_sigma"] * sigma

    low = None
    if visibility is not None:
        low = np.asarray(visibility) < P["low_vis"]

    def occl_len(j, t):
        if low is None or not low[t, j]:
            return 0
        a = t
        while a > 0 and low[a - 1, j]:
            a -= 1
        b = t
        while b < T - 1 and low[b + 1, j]:
            b += 1
        return b - a + 1

    rows, accepted = [], []
    for j in range(33):
        for a, b in _runs(flag[:, j]):
            L = b - a + 1
            pre, nxt = a - 1, b + 1
            row = dict(joint=j, start_frame=a, end_frame=b, n_frames=L,
                       hampel_dist_mm=round(float(r[a:b + 1, j].max()), 1),
                       sigma_mm=round(float(sigma[j]), 2),
                       visibility_min=round(float(np.asarray(visibility)[a:b + 1, j].min()), 3)
                       if visibility is not None else np.nan)
            if pre < 0 or nxt >= T:
                row.update(decision="skipped", reason="시퀀스 경계 (앞뒤 정상 프레임 없음)")
                rows.append(row)
                continue
            wgt = ((np.arange(a, b + 1) - pre) / (nxt - pre))[:, None]
            ref = mm[pre, j] * (1 - wgt) + mm[nxt, j] * wgt
            exc = float(np.linalg.norm(mm[a:b + 1, j] - ref, axis=1).max())
            gap = float(np.linalg.norm(mm[nxt, j] - mm[pre, j]))
            v_in = float(np.linalg.norm(mm[a, j] - mm[pre, j]))
            v_out = float(np.linalg.norm(mm[nxt, j] - mm[b, j]))
            row.update(excursion_mm=round(exc, 1), return_gap_mm=round(gap, 1),
                       speed_in_mm=round(v_in, 1), speed_out_mm=round(v_out, 1))
            reasons = []
            if L > P["max_run"]:
                reasons.append(f"연속 {L}프레임 > {P['max_run']} (순간 튐 아님)")
            if exc < P["min_excursion_mm"]:
                reasons.append(f"벗어난 거리 {exc:.0f}mm < {P['min_excursion_mm']:.0f}mm (미세 떨림 수준)")
            if gap > P["return_ratio"] * exc:
                reasons.append(f"복귀하지 않음 (앞뒤 거리 {gap:.0f}mm > {P['return_ratio']}×{exc:.0f}mm) → 연속 동작")
            if j in P["protect_joints"]:
                reasons.append("몸통 관절 → 좌우/깊이(방향) 문제로 분리, 이상치 보간 대상 아님")
            if excl & set(range(pre, nxt + 1)):
                reasons.append("좌우 교정 '불확실' 구간 → 라벨/깊이 문제로 분리, 보간 안 함")
            ol = occl_len(j, a)
            if ol >= P["occlusion_frames"]:
                reasons.append(f"장시간 가림 구간 (visibility<{P['low_vis']} {ol}프레임)")
            if reasons:
                row.update(decision="skipped", reason="; ".join(reasons))
            else:
                row.update(decision="corrected", reason="Hampel 후보 + 짧은 out-and-back (앞뒤 정상 프레임으로 복귀)")
                accepted.append((j, a, b))
            rows.append(row)


    ranges = {j: [] for j in range(33)}
    cause = {}
    for j, a, b in accepted:
        ranges[j].append((a, b))
        for t in range(a, b + 1):
            cause[(j, t)] = "detected"

    def covered(m, a, b):
        return any(aa <= a and b <= bb for aa, bb in ranges[m])

    group_ranges = []
    for g, members in OUTLIER_GROUPS.items():
        seg = sorted({(a, b) for j in members for a, b in ranges[j]})
        for a, b in seg:
            group_ranges.append((g, a, b))
            for m in members:
                if covered(m, a, b) or flag[a - 1, m] or flag[b + 1, m]:
                    continue
                ranges[m].append((a, b))
                for t in range(a, b + 1):
                    cause.setdefault((m, t), f"propagated ({g})")

    def interp(arr, j, a, b):
        pre, nxt = a - 1, b + 1
        u = ((np.arange(a, b + 1) - pre) / (nxt - pre))[:, None]
        arr[a:b + 1, j] = seq[pre, j] * (1 - u) + seq[nxt, j] * u

    fixed = seq.copy()
    for j in range(33):
        for a, b in ranges[j]:
            interp(fixed, j, a, b)


    parent_child = {"left_hand": (13, 15), "right_hand": (14, 16), "left_foot": (25, 27), "right_foot": (26, 28)}

    def chain_dev(arr, pj, cj, a, b):
        L = np.linalg.norm(arr[a - 1:b + 2, pj] - arr[a - 1:b + 2, cj], axis=1)
        ref = np.linspace(L[0], L[-1], len(L))
        return float(np.max(np.abs(L[1:-1] - ref[1:-1]) / np.maximum(ref[1:-1], 1e-6)))

    for g, a, b in group_ranges:
        pj, cj = parent_child[g]
        d0 = chain_dev(fixed, pj, cj, a, b)
        if d0 <= P["chain_dev"]:
            continue
        trial = fixed.copy()
        interp(trial, pj, a, b)
        d1 = chain_dev(trial, pj, cj, a, b)
        note = f"{JOINT_NAMES_SHORT.get(pj, pj)} 길이 편차 {100 * d0:.0f}%"
        if d1 <= P["chain_dev"] and pj not in P["protect_joints"] and not (flag[a - 1, pj] or flag[b + 1, pj]):
            fixed = trial
            ranges[pj].append((a, b))
            for t in range(a, b + 1):
                cause.setdefault((pj, t), f"chain ({g}: {note} → {100 * d1:.0f}%)")
        else:
            for m in OUTLIER_GROUPS[g]:
                fixed[a:b + 1, m] = seq[a:b + 1, m]
                ranges[m] = [(aa, bb) for aa, bb in ranges[m] if not (a <= aa and bb <= b)]
                for t in range(a, b + 1):
                    cause.pop((m, t), None)
            for r_ in rows:
                if r_["joint"] in OUTLIER_GROUPS[g] and r_["decision"] == "corrected" and a <= r_["start_frame"] <= b:
                    r_.update(decision="skipped",
                              reason=f"사슬 불일치로 보정 취소 ({note}, 부모 관절 보간 후 {100 * d1:.0f}%)")

    ch = []
    for (j, t), c in sorted(cause.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ch.append(dict(frame=t, joint=j, cause=c,
                       x_before=seq[t, j, 0], y_before=seq[t, j, 1], z_before=seq[t, j, 2],
                       x_after=fixed[t, j, 0], y_after=fixed[t, j, 1], z_after=fixed[t, j, 2],
                       moved_mm=float(np.linalg.norm(fixed[t, j] - seq[t, j]) * 1000),
                       visibility=float(np.asarray(visibility)[t, j]) if visibility is not None else np.nan))
    candidates = pd.DataFrame(rows)
    changes = pd.DataFrame(ch)
    if len(changes):
        changes = changes.sort_values(["frame", "joint"]).reset_index(drop=True)
    return fixed, candidates, changes


SMOOTH_STRONG_JOINTS = list(range(15, 23)) + list(range(27, 33))


def _ma(x, window):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(x, size=int(window), axis=0, mode="nearest")


def _sg(x, window, polyorder):
    from scipy.signal import savgol_filter
    w = int(window)
    if w > len(x):
        w = len(x) if len(x) % 2 else len(x) - 1
    if w <= polyorder:
        return x.copy()
    return savgol_filter(x, w, int(polyorder), axis=0, mode="interp")


def _bw(x, fps, cutoff, order=4):
    from scipy.signal import butter, filtfilt
    b, a = butter(int(order), float(cutoff) / (0.5 * float(fps)), btype="low")
    padlen = min(3 * max(len(a), len(b)), len(x) - 1)
    if padlen < 1:
        return x.copy()
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=padlen)


def temporal_filter(x, method, fps=30.0, **kw):
    """x: (n,33,3). method: 'ma'(window) | 'sg'(window, polyorder) | 'bw'(cutoff, order)"""
    if method == "ma":
        return _ma(x, kw["window"])
    if method == "sg":
        return _sg(x, kw["window"], kw.get("polyorder", 2))
    if method == "bw":
        return _bw(x, fps, kw["cutoff"], kw.get("order", 4))
    raise ValueError(method)


def smooth_motion(seq, method, fps=30.0, base=None, strong=None, protect_frames=None, min_segment=9):
    """seq            : (T,33,3) 입력 (기본: FlipFix + Outlier Correction)"""
    seq = np.asarray(seq, dtype=np.float64)
    T = seq.shape[0]
    prot = np.zeros(T, dtype=bool)
    if protect_frames is not None:
        idx = [int(f) for f in protect_frames if 0 <= int(f) < T]
        prot[idx] = True
    out = seq.copy()
    for a, b in _runs(~prot):
        seg = seq[a:b + 1]
        if len(seg) < min_segment:
            continue
        sm = temporal_filter(seg, method, fps, **base)
        if strong is not None:
            st = temporal_filter(seg, method, fps, **strong)
            sm[:, SMOOTH_STRONG_JOINTS, :] = st[:, SMOOTH_STRONG_JOINTS, :]
            sm[:, :, 2] = st[:, :, 2]
        out[a:b + 1] = sm
    return out


FOOT_JOINTS_ALL = [27, 28, 29, 30, 31, 32]
FOOT_SIDES = {"left": [27, 29, 31], "right": [28, 30, 32]}


def _apply_y_offset(seq, g):
    out = np.asarray(seq, dtype=np.float64).copy()
    out[:, :, 1] += np.asarray(g)[:, None] if np.ndim(g) else g
    return out


def height_fixed_offset(seq, percentile=5.0):
    """고정 오프셋: 프레임별 최저 발 관절 높이의 하위 percentile 값을 y=0 으로 (모든 프레임 동일 이동)."""
    foot_min = np.asarray(seq)[:, FOOT_JOINTS_ALL, 1].min(axis=1)
    g = -float(np.percentile(foot_min, percentile))
    return _apply_y_offset(seq, g), np.full(len(seq), g)


def detect_foot_contacts(seq, visibility=None, fps=30.0, vy_thr_mm=15.0, height_tol_mm=40.0, min_vis=0.5):
    """접지 후보 검출 (발별). 골반 중심 좌표에서는 딛고 있는 발도 몸이 움직이면 같이 움직이므로"""
    from scipy.ndimage import median_filter
    seq = np.asarray(seq)
    T = seq.shape[0]
    contact = np.zeros((T, 2), dtype=bool)
    foot_h = np.zeros((T, 2))
    for k, js in enumerate(FOOT_SIDES.values()):
        foot_h[:, k] = seq[:, js, 1].min(axis=1)
        vy = np.abs(np.r_[0.0, np.diff(foot_h[:, k])]) * 1000.0
        contact[:, k] = median_filter(vy, size=5, mode="nearest") < vy_thr_mm
        if visibility is not None:
            contact[:, k] &= np.asarray(visibility)[:, js].mean(axis=1) >= min_vis
    lower = foot_h.min(axis=1, keepdims=True)
    contact &= (foot_h - lower) * 1000.0 < height_tol_mm
    return contact, foot_h


def height_contact_based(seq, visibility=None, fps=30.0, smooth_cutoff=2.0, **contact_kw):
    """접지 후보 기반 높이 보정:"""
    seq = np.asarray(seq, dtype=np.float64)
    contact, foot_h = detect_foot_contacts(seq, visibility, fps, **contact_kw)
    T = len(seq)
    any_c = contact.any(axis=1)
    h_c = np.where(contact, foot_h, np.inf).min(axis=1)
    t = np.arange(T)
    if any_c.sum() < 2:
        return height_fixed_offset(seq)[0], height_fixed_offset(seq)[1], contact
    g = -np.interp(t, t[any_c], h_c[any_c])
    g = _bw(g[:, None, None], fps, smooth_cutoff, 2)[:, 0, 0]
    return _apply_y_offset(seq, g), g, contact


def height_contact_floor(seq, visibility=None, fps=30.0, **kw):
    """접지 후보 기반 + 침투 방지 하한: g(t) = max(g_contact(t), −최저 발 높이(t))"""
    seq = np.asarray(seq, dtype=np.float64)
    _, g_c, contact = height_contact_based(seq, visibility, fps, **kw)
    g_floor = -seq[:, FOOT_JOINTS_ALL, 1].min(axis=1)
    g = np.maximum(g_c, g_floor)
    return _apply_y_offset(seq, g), g, contact


TORSO_FLIP_PARAMS = dict(yaw_jump_deg=60.0, max_len=4, return_deg=75.0)


def fix_torso_flips(seq, params=None):
    p = dict(TORSO_FLIP_PARAMS, **(params or {}))
    X = seq.copy()
    T = len(X)
    yaw = _yaw_deg(X, 11, 12)
    fixed = []
    t = 1
    while t < T - 1:
        jin = (yaw[t] - yaw[t - 1] + 180) % 360 - 180
        if abs(jin) >= p["yaw_jump_deg"]:
            a = t - 1
            for e in range(t, min(T - 1, t + p["max_len"])):
                b = e + 1
                jout = (yaw[b] - yaw[e] + 180) % 360 - 180
                back = abs(jout) >= p["yaw_jump_deg"] and np.sign(jout) != np.sign(jin)
                if back and abs(_ang_diff(yaw[b], yaw[a])) <= p["return_deg"]:
                    w = (np.arange(t, b) - a) / (b - a)
                    X[t:b] = (1 - w)[:, None, None] * X[a] + w[:, None, None] * X[b]
                    fixed.append((t, b - 1))
                    t = b
                    break
        t += 1
    return X, fixed


FINAL_CONFIG = dict(
    lr_correction=dict(params=FLIP_PARAMS, whole_body_recheck=True),
    outlier=dict(params=dict(OUTLIER_PARAMS, half_window=5, n_sigma=5.0), torso_flip=TORSO_FLIP_PARAMS),
    smoothing=dict(method="bw", base=dict(cutoff=12.0, order=4), strong=None, min_segment=9),
    height=dict(contact=dict(vy_thr_mm=15.0, height_tol_mm=40.0, min_vis=0.5), smooth_cutoff=2.0),
)


def load_visibility(npz_path, T):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(float)
    return df.sort_values(["frame", "landmark"])["visibility"].to_numpy().reshape(T, 33)


def step1_lr_fix(X, V, cfg=FINAL_CONFIG):
    """① 좌우 라벨 교정. 반환: 교정 모션, 교환 반영 visibility, 사건 보고서, 불확실 프레임(±1)"""
    c = cfg["lr_correction"]
    X, V, rep = correct_lr_label_swaps(X, V, c["params"], whole_body_recheck=c["whole_body_recheck"])
    unc = set()
    for _, g in rep[rep.decision == "uncertain"].groupby("event_id"):
        unc.update(range(int(g.event_start.min()) - 1, int(g.event_end.max()) + 2))
    return X, V, rep, sorted(unc)


def step2_outlier(X, V, uncertain, cfg=FINAL_CONFIG):
    """② 관절 이상치 보간(Hampel) + 몸통 방향 순간 뒤집힘 전신 보간."""
    X, _, changes = detect_and_interpolate_outliers(X, V, set(uncertain), cfg["outlier"]["params"])
    X, flips = fix_torso_flips(X, cfg["outlier"]["torso_flip"])
    return X, changes, flips


def step3_smoothing(X, fps, cfg=FINAL_CONFIG):
    """③ Butterworth 12 Hz zero-phase. 뒤집힘을 2단계에서 보간했으므로 보호 구간 없이 전체 적용."""
    s = cfg["smoothing"]
    return smooth_motion(X, s["method"], fps, s["base"], s["strong"], [], s["min_segment"])


def step4_height(X, V, fps, cfg=FINAL_CONFIG):
    """④ 접지 기반 + 침투 방지 높이 보정 (전신 평행이동)."""
    h = cfg["height"]
    return height_contact_floor(X, V, fps, smooth_cutoff=h["smooth_cutoff"], **h["contact"])


FPS = 30.0
OUT = os.path.join(ROOT, "data", "output", "1_temporal_postprocess")
UNITY = os.path.join(ROOT, "data", "output", "unity_csv")


def find_npz():
    paths = [p for p in glob(os.path.join(ROOT, "data", "raw_keypoints", "*.npz")) if not p.endswith("_pose2d.npz")]
    return max(paths, key=os.path.getmtime)


def run_improve1(npz):
    """단계별 결과를 dict 로 반환 (개선 2·최종 단계가 그대로 이어서 사용)."""
    raw = load_raw_keypoints(npz).astype(np.float64)
    vis = load_visibility(npz, len(raw))
    x1, v1, lr_report, uncertain = step1_lr_fix(raw, vis)
    x2, outlier_changes, torso_flips = step2_outlier(x1, v1, uncertain)
    x3 = step3_smoothing(x2, FPS)
    x4, _, _ = step4_height(x3, v1, FPS)
    return dict(raw=raw, vis=vis, vis1=v1, stage2=x2, improve1=x4, baseline=create_height_corrected_target(raw),
                lr_report=lr_report, outlier_changes=outlier_changes, torso_flips=torso_flips)


def plot(r):
    """좌우 뒤집힘(어깨 방향 급변)과 순간 튐(f577 왼손목) 전후 비교."""
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(2, 1, figsize=(12, 6))
    for P, col, nm in [(r["raw"], "#2a78d6", "Raw"), (r["improve1"], "#008300", "개선 1")]:
        v = P[:, 12] - P[:, 11]
        yaw = np.degrees(np.arctan2(v[:, 2], v[:, 0]))
        axs[0].plot(np.abs((np.diff(yaw) + 180) % 360 - 180), color=col, lw=0.9, label=nm)
        hip = (P[:, 23] + P[:, 24]) / 2
        t = np.arange(560, 595)
        axs[1].plot(t, (P[t, 15, 0] - hip[t, 0]) * 1000, color=col, lw=1.6, marker="o", ms=3, label=nm)
    axs[0].axhline(60, color="k", ls="--", lw=0.8)
    axs[0].set_ylabel("어깨 방향 변화 [°/frame]")
    axs[0].set_title("좌우 라벨 뒤집힘: 한 프레임에 60° 이상 도는 프레임 제거")
    axs[1].set_ylabel("왼손목 x (골반 기준) [mm]")
    axs[1].set_title("순간 튐 보간: f577 가려진 왼손이 0.68 m 튀었다 복귀")
    axs[1].set_xlabel("frame")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lr_flip_and_spike.png"), dpi=200)
    plt.close(fig)


def save(motion, name, unity_name=None, out=OUT):
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, name + ".npy"), motion)
    if unity_name:
        os.makedirs(UNITY, exist_ok=True)
        export_unity_csv(motion, os.path.join(UNITY, unity_name + ".csv"))


if __name__ == "__main__":
    r = run_improve1(find_npz())
    save(r["raw"], "raw", "1_Raw")
    save(r["baseline"], "professor_baseline", "2_Professor_Baseline")
    save(r["improve1"], "improve1_temporal", "3_Improve1_Temporal")
    r["lr_report"].to_csv(os.path.join(OUT, "lr_label_events.csv"), index=False, encoding="utf-8-sig")
    r["outlier_changes"].to_csv(os.path.join(OUT, "outlier_changes.csv"), index=False, encoding="utf-8-sig")
    plot(r)
