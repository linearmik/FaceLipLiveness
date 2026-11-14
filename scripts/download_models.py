from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}


def download_buffalo_l() -> None:
    # InsightFace가 root/models/<name>/ 아래에 받으므로 root는 프로젝트 루트로 지정한다.
    # 그래야 models/buffalo_l/ 에 들어가고 models/models/ 중첩이 생기지 않는다.
    dst = MODELS_DIR / "buffalo_l"
    if (dst / "w600k_r50.onnx").exists():
        print(f"[skip] {dst}")
        return
    from insightface.app import FaceAnalysis

    print("[down] buffalo_l (InsightFace)")
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(MODELS_DIR.parent),
        allowed_modules=["detection", "recognition"],  # FaceAnalysis 는 detection 이 필수
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1)
    print(f"[ok]   {dst}")


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dst = MODELS_DIR / name
        if dst.exists():
            print(f"[skip] {dst}")
            continue
        print(f"[down] {url}")
        urlretrieve(url, dst)
        print(f"[ok]   {dst} ({dst.stat().st_size / 1e6:.1f} MB)")

    download_buffalo_l()


if __name__ == "__main__":
    main()