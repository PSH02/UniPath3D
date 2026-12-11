# 3d_exp 파일 안내

이 폴더는 UniPath3D의 탐색, 맵 생성, 학생 모델 학습, 고정 평가 코드를 담는다. 모든 스크립트는 같은 폴더의 모듈을 직접 불러오므로 폴더 구조를 바꾸지 않고 실행한다.

파일 이름 끝의 네 자리 숫자(`_1210` 등)는 작성 날짜(월일)다. 고정 평가 잠금 파일(`LOCK_*.json`)이 파일 이름과 SHA-256 해시를 함께 기록하므로, 평가 재현성을 지키기 위해 이름과 내용을 바꾸지 않았다.

## 최종 방법

| 파일 | 위치 | 역할 |
| --- | --- | --- |
| [`exp_coarse_face_1204.py`](exp_coarse_face_1204.py) | `face_coarse` (29행) | 면 연결 거친 격자를 만들고 목표에서 BFS를 실행해 우회 보정값 `K_c`를 계산한다. |
| [`demo_final_1210.py`](demo_final_1210.py) | `student_correction` (85행), `mixed_heuristic` (93행), `astar_order` (62행) | 학생 모델 보정값 `K_s`를 구하고 `K = K_c × K_s^0.25`로 결합한 뒤 A*로 탐색한다. 시연 영상과 수치도 만든다. |
| [`eval_calib_1201.py`](eval_calib_1201.py) | `apply_rule` (35행) | 보정값을 휴리스틱으로 바꾸는 규칙 `pow0.80_x1.5`, 곧 `h = 1.5 × M × K^0.8`을 적용한다. |
| [`train3d_trans.py`](train3d_trans.py) | `make_model` (67행), `make_input` (548행), `predict_cf` (595행) | 교사 모델(`trans_xl`)과 학생 모델(`trans_lite`)의 구조, 모델 입력, 보정계수 추론을 정의한다. |
| [`maps3d.py`](maps3d.py) | `bfs_dist` (167행), `astar` (188행) | 정답 거리 BFS와 맨해튼 A*를 제공한다. |

## 모델 학습

| 파일 | 역할 |
| --- | --- |
| [`train3d_v4.py`](train3d_v4.py) | 정답 거리로 교사 모델을 학습한다. 학습 맵 종류와 섞는 비율을 `--train`으로 정한다. |
| [`distill3d.py`](distill3d.py) | 교사 3개의 예측과 정답을 함께 써서 학생 모델을 지식 증류로 학습한다. |
| [`fast_geo_open.py`](fast_geo_open.py) | 교사 출력의 열린 공간 내부를 평활화하는 `geo_open` 후처리다. |
| [`train3d_v3.py`](train3d_v3.py) | UPath식 학습 맵(`beta`, `beta_fig`)과 공통 학습 함수를 제공한다. |
| [`struct_maps3d.py`](struct_maps3d.py) | 판, 판 묶음, 구멍 같은 구조 요소를 더한 학습 맵(`beta_layer`, `beta_struct2` 등 5종)을 만든다. |
| [`geo_maps3d.py`](geo_maps3d.py) | 개발 중 시험한 학습 맵 생성기다. 최종 모델에는 쓰지 않았고 `train3d_v4.py`가 불러온다. |
| [`ft3d_v5_kd_lite_broad_48k_geo1_s1.pth`](ft3d_v5_kd_lite_broad_48k_geo1_s1.pth) | 최종 학생 모델 Lite(2.4 MB)다. 고정 평가와 시연에 쓴다. |
| [`ft3d_v5_kd_tiny_48k.pth`](ft3d_v5_kd_tiny_48k.pth), [`ft3d_v5_kd_ds_lite_broad_48k_s1.pth`](ft3d_v5_kd_ds_lite_broad_48k_s1.pth) | 발표 페이지의 모델 비교용 학생 모델 Tiny, DS-Lite다. |

## 맵 생성

| 파일 | 역할 |
| --- | --- |
| [`maps3d.py`](maps3d.py), [`maps3d_v2.py`](maps3d_v2.py), [`maps3d_v3.py`](maps3d_v3.py) | 평가 맵 4종(다층 건물, 지하 동굴, 3D 미로, 산악 지형)을 만든다. 고정 평가는 `maps3d_v3.generate`를 쓴다. |
| [`val_maps3d.py`](val_maps3d.py) | 설정을 고를 때만 쓴 검증 맵(수직 연결부, 긴 터널)을 만든다. |
| [`voronoi3d_1210.py`](voronoi3d_1210.py) | 개발에 쓰지 않은 새 평가 맵인 3D 보로노이 방을 만든다. |
| [`warframe3d.py`](warframe3d.py) | Moving AI Warframe 맵을 64³ 조각으로 자른다. |
| [`warframe3d_ref.py`](warframe3d_ref.py) | 선행 연구(TransPath, UPath)와 같은 난이도 필터로 문제를 뽑는다. 모든 고정 평가가 이 필터를 쓴다. |

## 평가

| 파일 | 역할 |
| --- | --- |
| [`eval_locked_1210.py`](eval_locked_1210.py) | 합성 맵 4종 고정 평가. [`PROTOCOL_locked_face_mix_1210.md`](PROTOCOL_locked_face_mix_1210.md), [`LOCK_1210.json`](LOCK_1210.json) |
| [`eval_warframe_face_mix_1210.py`](eval_warframe_face_mix_1210.py) | Warframe 외부 벤치마크 고정 평가. [`PROTOCOL_warframe_face_mix_1210.md`](PROTOCOL_warframe_face_mix_1210.md), [`LOCK_warframe_face_mix_1210.json`](LOCK_warframe_face_mix_1210.json) |
| [`eval_voronoi_1210.py`](eval_voronoi_1210.py) | 3D 보로노이 방 고정 평가. [`PROTOCOL_voronoi_1210.md`](PROTOCOL_voronoi_1210.md), [`LOCK_voronoi_1210.json`](LOCK_voronoi_1210.json) |
| [`val_eval.py`](val_eval.py) | 검증 맵 3종 평가와 모델 불러오기(`load`)를 제공한다. |

각 고정 평가 스크립트는 실행 전에 잠금 파일의 해시를 확인하고, 같은 이름의 결과 파일이 있으면 실행하지 않는다. 저장소에 포함된 결과는 [`../results/`](../results/)에 있다.

## 개발 단계 스크립트

아래 파일은 개발 중 진단과 비교 실험에 쓴 스크립트다. 위 파일들이 이 스크립트의 도우미 함수(문제 묶음, 학습 맵 목록, 시각화 등)를 불러오기 때문에 함께 포함했다. 최종 결과를 재현하는 데 직접 실행할 필요는 없다.

| 파일 | 내용 | 불러오는 곳 |
| --- | --- | --- |
| [`exp_coarse_1204.py`](exp_coarse_1204.py) | 첫 거친 격자 휴리스틱(모두 막힌 묶음만 벽으로 처리) | `exp_coarse_face_1204.py` |
| [`diag_indist_1204.py`](diag_indist_1204.py) | 학습 맵과 검증 맵에서 학습 보정의 오차 비교 | `exp_coarse_face_1204.py` |
| [`eval_geoctx_pilot_1203.py`](eval_geoctx_pilot_1203.py), [`eval_ratio_stage2_1204.py`](eval_ratio_stage2_1204.py) | 학습 맵 생성기 비교 평가 | `exp_coarse_1204.py`, `diag_indist_1204.py` |
| [`probe_blob_1203.py`](probe_blob_1203.py) | 빈 공간에 떠 있는 장애물에 대한 보정 확인 | 위 두 평가 |
| [`ens_eval.py`](ens_eval.py), [`summarize_1119.py`](summarize_1119.py) | 시드 앙상블 평가와 결과 요약 | `fast_geo_open.py` |
| [`viz_search_gif.py`](viz_search_gif.py) | 10주차 탐색 GIF 생성 | `demo_final_1210.py`(벽 표면 그리기) |
