# UniPath3D

**학습 기반 휴리스틱을 적용한 3차원 복셀 길찾기**

소프트웨어융합캡스톤디자인 · 박성현

벽과 층이 많은 3차원 맵에서는 맨해튼 거리만 쓰는 A*가 목표까지 필요한 우회 거리를 작게 추정해 탐색을 반복한다. UniPath3D는 거친 격자에서 큰 우회를 파악하고 작은 학생 모델로 휴리스틱을 보정한다. 개발과 검증에 사용하지 않은 맵 4종의 고정 평가에서 A* 대비 확장 노드 수는 평균 **5.2–6.5%**, 최단 경로 대비 평균 비용 증가는 **0.57–1.86%**였다.

## 시연

### Gradio 발표 페이지

Python 3.12 가상환경에서 저장소 루트 기준으로 실행한다.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo.txt
python app.py
```

[로컬 시연 페이지](http://127.0.0.1:7860)에서는 3D 맵을 최대 네 개까지 동시에 볼 수 있다. **재생**을 누르면 선택한 맵의 탐색 순서를 약 12초 동안 재생한다. 맵마다 확장 노드와 경로 비용을 표시하고 아래 표에서 방법별 최종 수치를 비교한다. 재생 시간은 시각화용이며 알고리즘의 실제 실행 시간은 확장 노드 수와 별개의 지표다.

3D 시연의 **시연 코드**에서 탐색 코드와 학습 가중치 갱신 코드를 바꿔 볼 수 있다. **탐색·학습 코드** 탭에는 거친 격자 BFS와 전체 지식 증류 루프가 있고, **2분 발표 순서** 탭에는 화면 조작과 멘트가 함께 적혀 있다. 시연은 저장된 모델로 추론한다. [2분 발표 순서](docs/presentation.md)

### 녹화 영상

![다층 건물의 동일한 출발점과 목표에서 A*, 가중 A*, UniPath3D의 탐색 비교](docs/demo/building.gif)

다층 건물 시드 `13100005`의 같은 문제에서 A*는 24,337개, 가중 A*는 28,733개, UniPath3D는 1,096개 노드를 확장했다. UniPath3D의 경로 비용은 223이고 최단 경로 비용은 219다.

[다층 건물 MP4](docs/demo/building.mp4) · [3D 미로 MP4](docs/demo/maze3d.mp4) · [시연 수치 JSON](docs/demo/demo.json)

## 실행

Python 3.12가 설치된 환경에서 저장소 루트 기준으로 실행한다. 최종 학생 모델이 저장소에 포함되어 있어 합성 맵 시연에는 추가 데이터가 필요 없다.

```bash
python -m venv .venv
```

Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, macOS/Linux에서는 `source .venv/bin/activate`로 활성화한다. 아래는 CPU로 다층 건물 시연의 수치만 재현하는 명령이다.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python 3d_exp/demo_final_1210.py building --device cpu --summary-only
```

결과는 `3d_exp/viz/demo/demo.json`에 생성된다. 스크립트는 새 시드에서 후보 12개를 평가하고, 고정 평가의 평균 확장 노드 비율에 가장 가까운 문제를 시연에 사용한다.

영상 재생성에는 PATH에 등록된 FFmpeg(`libx264` 지원)와 한글 글꼴이 필요하다. 아래 명령은 두 맵의 GIF, MP4, 최종 프레임 PNG를 같은 폴더에 생성한다.

```bash
python 3d_exp/demo_final_1210.py building maze3d --device cpu
```

## 탐색 방법

1. 입력은 한 변이 64칸인 복셀 격자다. 면을 공유하는 빈 칸으로 한 번에 한 칸씩 이동한다.
2. 복셀을 `2 × 2 × 2` 묶음으로 줄인다. 공유 면 양쪽에 서로 맞닿은 빈 칸이 있을 때만 두 묶음을 연결한다. 목표에서 거친 격자 BFS를 실행해 우회 보정값 `K_c`를 계산한다.
3. 지식 증류로 학습한 학생 모델의 보정값 `K_s`를 결합한다. 맨해튼 거리 `M`, 결합값 `K = K_c × K_s^0.25`에 대해 탐색 휴리스틱은 `h = 1.5 × M × K^0.8`이다.

## 주요 소스 코드

| 내용 | 파일 |
| --- | --- |
| 면 연결 거친 격자와 BFS (`K_c`) | [`3d_exp/exp_coarse_face_1204.py`](3d_exp/exp_coarse_face_1204.py) `face_coarse` |
| 학생 보정 결합과 A* 탐색 | [`3d_exp/demo_final_1210.py`](3d_exp/demo_final_1210.py) `student_correction`, `mixed_heuristic`, `astar_order` |
| 휴리스틱 규칙 `h = 1.5 × M × K^0.8` | [`3d_exp/eval_calib_1201.py`](3d_exp/eval_calib_1201.py) `apply_rule` |
| 교사·학생 모델 구조 | [`3d_exp/train3d_trans.py`](3d_exp/train3d_trans.py) `make_model` |
| 교사 학습, 학생 지식 증류 | [`3d_exp/train3d_v4.py`](3d_exp/train3d_v4.py), [`3d_exp/distill3d.py`](3d_exp/distill3d.py) `train_distill` |
| 고정 평가 | [`3d_exp/eval_locked_1210.py`](3d_exp/eval_locked_1210.py), [`3d_exp/eval_warframe_face_mix_1210.py`](3d_exp/eval_warframe_face_mix_1210.py), [`3d_exp/eval_voronoi_1210.py`](3d_exp/eval_voronoi_1210.py) |

`3d_exp/`의 파일별 역할은 [3d_exp 파일 안내](3d_exp/README.md)에 정리했다.

## 고정 평가

제안서의 목표는 맵 유형별 평균 확장 노드 비율 50% 이하, 최단 경로 대비 평균 비용 증가 5% 이하였다. 합성 맵 주 평가의 네 유형 모두 두 기준을 충족했다. 확장 노드 비율은 같은 문제에서의 맨해튼 A* 확장 노드 수를 기준으로 계산한 뒤 문제별로 평균했다.

| 평가 맵 | 문제 수 | A* 대비 확장 노드 | 최단 경로 대비 비용 증가 |
| --- | ---: | ---: | ---: |
| 다층 건물 | 1,000 | 5.2% | +1.50% |
| 지하 동굴 | 1,000 | 5.5% | +1.86% |
| 3D 미로 | 1,000 | 6.3% | +0.57% |
| 산악 지형 | 1,000 | 6.5% | +1.02% |
| Warframe 복셀 조각 | 1,166 | 7.6% | +1.16% |
| 3D 보로노이 방 | 1,000 | 84.2% | +4.24% |

비스듬한 얇은 벽이 있는 보로노이 방에서는 탐색량 목표에 미달했다. Warframe 평가는 44개 맵에서 잘라낸 복셀 조각에 6방향 이동 문제를 새로 뽑았다. 확장 노드 지표는 탐색 단계만 집계하며, 목표마다 거친 격자 BFS와 모델 추론 비용이 추가된다.

| 평가 | 프로토콜 | 저장된 결과 |
| --- | --- | --- |
| 합성 맵 | [평가 설계](3d_exp/PROTOCOL_locked_face_mix_1210.md) | [합성 맵 JSON](results/results_locked_1210.json) |
| Warframe | [평가 설계](3d_exp/PROTOCOL_warframe_face_mix_1210.md) | [Warframe JSON](results/results_warframe_face_mix_1210.json) |
| 보로노이 방 | [평가 설계](3d_exp/PROTOCOL_voronoi_1210.md) | [보로노이 JSON](results/results_voronoi_1210.json) |

### 전체 평가 다시 실행

전체 평가는 CUDA 지원 NVIDIA GPU와 CUDA용 PyTorch가 필요하다. 기존 실행 환경은 Python 3.12.6과 PyTorch 2.6.0+cu124였다. 새 가상환경에서 아래처럼 CUDA용 PyTorch를 설치한 후 실행한다.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python 3d_exp/eval_locked_1210.py
python 3d_exp/eval_voronoi_1210.py
```

Warframe 평가에는 Moving AI의 원본 압축 파일이 필요하다. 아래 명령은 ZIP을 내려받아 실행기가 찾는 위치에 풀어 놓는다.

```bash
python -c "from pathlib import Path; Path('3d_exp/ext_warframe/raw').mkdir(parents=True, exist_ok=True)"
curl -fL https://movingai.com/benchmarks/warframe/warframe.zip -o 3d_exp/ext_warframe/raw/warframe.zip
python -m zipfile -e 3d_exp/ext_warframe/raw/warframe.zip 3d_exp/ext_warframe/raw
python 3d_exp/eval_warframe_face_mix_1210.py
```

Windows PowerShell에서 위 다운로드 명령의 `curl`은 `curl.exe`로 실행한다. 평가 스크립트는 잠금 파일에 기록된 SHA-256을 확인하며, 새 결과를 `3d_exp/results_*.json`에 저장한다. 같은 이름의 출력이 이미 있으면 실행을 종료한다.

## 모델 학습 재현

저장소에는 학습을 마친 학생 모델만 들어 있다. 처음부터 다시 학습하려면 CUDA GPU에서 `3d_exp/` 폴더로 이동해 교사 3개를 학습한 뒤 학생 모델을 증류한다. 학습 맵은 매 스텝 새로 생성하므로 별도 데이터가 필요 없다.

1. 교사 모델(`trans_xl`, 96,000스텝)을 시드 1, 2, 3으로 각각 학습한다. 아래는 시드 1의 명령이다.

```bash
cd 3d_exp
python train3d_v4.py --gen v3 --arch trans_xl --train beta_fig:0.5,beta_layer:0.5 --steps 96000 --lr 0.0015 --cons 0.1 --k_smooth 0.005 --ema 0.0 --grad_clip 1.0 --seed 1 --name best_trans_xl_96k_s1
```

2. 교사 3개로 학생 모델(`trans_lite`, 48,000스텝)을 증류한다. 결과는 `ft3d_v5_kd_lite_broad_48k_geo1_s1.pth`로 저장된다.

```bash
python distill3d.py --arch trans_lite --teachers ft3d_v5_best_trans_xl_96k_s1.pth ft3d_v5_best_trans_xl_96k_s2.pth ft3d_v5_best_trans_xl_96k_s3.pth --teacher_geo_open --aug_axes --train beta:1,beta_fig:1,beta_layer:1,beta_struct2:1,beta_stack:1,beta_layer_open:1,beta_layer_open_noisy:1 --steps 48000 --lr 0.002 --alpha 0.6 --w_log 0 --k_grad_kd 0 --w_rel 0 --cons 0.1 --ema 0.0 --grad_clip 1.0 --seed 1 --name kd_lite_broad_48k_geo1_s1
```

다시 학습한 가중치는 해시가 달라지므로 고정 평가 스크립트의 잠금 확인을 통과하지 않는다. 고정 평가 수치는 저장소에 포함된 가중치로 재현한다.

## 파일 구성

| 위치 | 내용 |
| --- | --- |
| [`app.py`](app.py) | Gradio 발표 페이지 |
| [`3d_exp/`](3d_exp/) | 탐색·맵 생성·학생 모델 코드, 고정 평가 스크립트와 모델 가중치 ([파일 안내](3d_exp/README.md)) |
| [`results/`](results/) | 고정 평가의 원본 결과 JSON |
| [`docs/demo/`](docs/demo/) | 시연 영상과 문제별 탐색 수치 |

## 참고 자료

- Kirilenko 외, *TransPath: Learning Heuristics for Grid-Based Pathfinding via Transformers* (AAAI 2023). 학습된 휴리스틱 보정계수와 인코더–트랜스포머–디코더 구조의 선행 연구. [논문](https://arxiv.org/abs/2212.11730)
- Brewer와 Sturtevant, *Benchmarks for Pathfinding in 3D Voxel Space* (SoCS 2018). Warframe 지형 데이터는 Digital Extremes가 제공했으며 Moving AI가 Open Data Commons Attribution License로 배포한다. [Moving AI 3D 벤치마크](https://movingai.com/benchmarks/voxels.html)
