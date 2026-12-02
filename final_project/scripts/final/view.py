"""결과 모션 재생 (교수님 PoseViser 사용, http://localhost:8080).

python scripts/final/view.py final              # 최종 단독
python scripts/final/view.py baseline final     # 두 버전 나란히 (왼쪽 / 오른쪽)
이름: raw, baseline, improve1, improve2, final
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser  # noqa: E402

FILES = dict(raw="1_temporal_postprocess/raw.npy", baseline="1_temporal_postprocess/professor_baseline.npy",
             improve1="1_temporal_postprocess/improve1_temporal.npy",
             improve2="2_xcross_arm_depth/improve2_xcross_arm_depth.npy", final="final/final.npy")

MAKER = dict(raw="scripts/intermediate/step1_temporal_fix.py", baseline="scripts/intermediate/step1_temporal_fix.py",
             improve1="scripts/intermediate/step1_temporal_fix.py", improve2="scripts/intermediate/step2_arm_fix.py",
             final="scripts/final/final_unity_fit.py")

if __name__ == "__main__":
    names = sys.argv[1:] or ["final"]
    bad = [n for n in names if n not in FILES]
    if bad:
        sys.exit(f"알 수 없는 이름: {bad}. 사용 가능: {', '.join(FILES)}")
    missing = [n for n in names if not os.path.exists(os.path.join(ROOT, "data", "output", FILES[n]))]
    if missing:   # 결과 .npy 는 GitHub 에 올리지 않음 → 먼저 만들어야 함
        sys.exit("결과 파일이 없습니다. 먼저 실행하세요:\n" +
                 "\n".join(f"  python {m}" for m in dict.fromkeys(MAKER[n] for n in missing)))
    seqs = [np.load(os.path.join(ROOT, "data", "output", FILES[n])) for n in names]
    vis = PoseViser(fps=30)
    # utils/viser_test.py(교수님 원본)는 항상 4242 를 출력하지만 실제 포트는 viser 기본값(보통 8080)이다.
    print(f"→ 실제 주소: http://localhost:{vis.server.get_port()}  (위의 4242 안내는 무시)")
    vis.server.scene.set_up_direction("+y")
    if len(seqs) == 1:
        vis.play_sequence(seqs[0])
    else:
        vis.pose_points.visible = False
        vis.pose_lines.visible = False
        vis.play_two_sequences(seqs[0], seqs[1])
