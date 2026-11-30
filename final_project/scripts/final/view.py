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

if __name__ == "__main__":
    names = sys.argv[1:] or ["final"]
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
