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


def download_voice_models() -> None:
    # 목소리 개인화(ECAPA)와 입-소리 동기(SyncNet). 없으면 처음 쓸 때 받지만, 데모 전에 미리 받아 두기
    import sys
    sys.path.insert(0, str(MODELS_DIR.parent))
    from src.voice.embed import EcapaEmbedder, _model
    from src.voice.syncnet import DEFAULT_WEIGHTS, download_weights
    e = EcapaEmbedder()
    print("[down] ECAPA-TDNN (SpeechBrain)")
    _model(e.source, e.savedir, e.device)
    print(f"[ok]   {e.savedir}")
    print(f"[ok]   {download_weights(DEFAULT_WEIGHTS)}")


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
    download_voice_models()


if __name__ == "__main__":
    main()