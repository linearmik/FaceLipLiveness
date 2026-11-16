# ② 얼굴 인식 임계값 평가: tests/fixtures/face/<사람>/*.jpg 를 읽어 genuine/impostor 쌍으로 EER 계산
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.metrics import far_frr  # noqa: E402
from src.face import embed  # noqa: E402
from src.face.evaluate import evaluate  # noqa: E402
from src.preprocess import geometry as G  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "face"
MODEL = ROOT / "models" / "face_landmarker.task"
OUT = ROOT / "results" / "face_eval"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_faces(lmk: FaceLandmarker) -> tuple[list[np.ndarray], list[str]]:
    faces, labels = [], []
    for person_dir in sorted(p for p in FIX.iterdir() if p.is_dir()):
        for img_path in sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[skip] 읽기 실패: {img_path.relative_to(ROOT)}")
                continue
            lm, _ = lmk.detect(img)
            if lm is None:
                print(f"[skip] 얼굴 없음: {img_path.relative_to(ROOT)}")
                continue
            aligned = G.align_face(img, G.get_kps5(lm))
            if aligned is None:
                print(f"[skip] 정렬 실패: {img_path.relative_to(ROOT)}")
                continue
            faces.append(aligned)
            labels.append(person_dir.name)
    return faces, labels


def main() -> None:
    if not MODEL.exists():
        sys.exit(f"{MODEL} 가 없습니다. python scripts/download_models.py 를 먼저 실행하세요.")
    if not FIX.exists():
        sys.exit(f"{FIX} 가 없습니다.")

    with FaceLandmarker(MODEL, video_mode=False) as lmk:
        faces, labels = load_faces(lmk)

    people = sorted(set(labels))
    print(f"\n사람 {len(people)}명, 사용 가능한 사진 {len(faces)}장")
    if len(people) < 2:
        sys.exit("사람이 2명 이상 필요합니다.")

    emb = embed(faces)
    sim = emb @ emb.T  # 정규화된 임베딩이므로 내적 = 코사인 유사도

    rows, genuine, impostor = [], [], []
    for i, j in itertools.combinations(range(len(faces)), 2):
        same = labels[i] == labels[j]
        s = float(sim[i, j])
        (genuine if same else impostor).append(s)
        rows.append({"a": f"{labels[i]}/{i}", "b": f"{labels[j]}/{j}",
                     "kind": "genuine" if same else "impostor", "similarity": s})

    result = evaluate(genuine, impostor)
    thr = result["threshold"]
    far, frr = far_frr(np.array(genuine), np.array(impostor), thr)

    print(f"\ngenuine 쌍 {len(genuine)}개, impostor 쌍 {len(impostor)}개")
    print(f"genuine 평균 {np.mean(genuine):.3f}, impostor 평균 {np.mean(impostor):.3f}")
    print(f"EER {result['eer']:.2%}, EER 임계값 {thr:.3f}")
    print(f"해당 임계값에서 FAR {far:.2%}, FRR {frr:.2%}")
    print("\n참고: 사람 수가 적어 결과가 특정 인물에 치우칠 수 있습니다.")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "kind", "similarity"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n쌍별 점수 저장: {OUT / 'pairs.csv'}")


if __name__ == "__main__":
    main()