"""전처리에 필요한 모델 파일을 models/ 에 내려받는다.

실행: python scripts/download_models.py
"""
from pathlib import Path
from urllib.request import urlretrieve

MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "models"
    out_dir.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dst = out_dir / name
        if dst.exists():
            print(f"[skip] {dst}")
            continue
        print(f"[down] {url}")
        urlretrieve(url, dst)
        print(f"[ok]   {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
