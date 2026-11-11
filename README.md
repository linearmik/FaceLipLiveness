# face-lipreading-liveness
Face recognition with random lip-reading challenge for liveness &amp; anti-spoofing

feat(face): buffalo_l 기반 얼굴 인식 모듈 추가

- model.py: buffalo_l 로더, embed() (512차원, L2 정규화)
- store.py: 사용자 임베딩 저장소 (npz, 원본 이미지 미저장)
- matcher.py: enroll, verify (similarity, min_similarity), identify
- config.py: 얼굴 모듈 전용 설정 로더 (src/common은 수정하지 않음)
- configs/thresholds.yaml: 임계값 및 경로 설정
- tests/test_face.py: 가짜 임베딩으로 등록/검증/식별 동작 확인
- requirements.txt: insightface, onnxruntime 추가
- scripts/download_models.py: buffalo_l 다운로드 (필요 시)
