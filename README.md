# face-lipreading-liveness
Face recognition with random lip-reading challenge for liveness &amp; anti-spoofing

<<<<<<< HEAD
## 폴더 구조

```
configs/        thresholds.yaml, face.yaml, lipreading.yaml, personalization.yaml, challenge_vocab.yaml
data/ models/ results/   (git 제외) 데이터, 체크포인트, 평가 결과
src/common/     공용 자료형(types), 지표(metrics), 설정 로더(config)
src/preprocess/ 영상 -> 모델 입력 (학습/인증 공통)
src/data/       processed 발화 목록(index), 화자 단위 split
src/challenge/  ③ 챌린지 생성/소비
src/face/       ② 얼굴 인식      model / train / evaluate / predict
src/lipreading/ ④ 립리딩         model / dataset / train / evaluate / predict
src/personalization/ ⑤ 입술 개인화  base(인터페이스) / dtw / evaluate
scripts/        CLI 진입점 (로직 없이 src 함수 호출)
```

의존 방향: `scripts -> 모델 패키지 -> data, preprocess -> common` (역방향 import 금지).
=======
