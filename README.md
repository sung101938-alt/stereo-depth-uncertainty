# Automotive Stereo Depth Uncertainty Analysis

**자율주행 스테레오 비전의 깊이 불확실성 전파: 이론·시뮬레이션과 실도로 SGBM 실측 비교**  
(전남대학교 기계공학부 지능형자동차 프로젝트 코드)

## 구성 파일

| 파일 | 설명 | 출력물 |
| :--- | :--- | :--- |
| `01_monte_carlo_fig1.py` | 10^6회 깊이 / 2×10^5회 속도 몬테카를로 검증(Table 2), 조건별 분기 거리 `D_c` 계산(Table 4) | `fig1_uncertainty.png` |
| `02_pipeline_diagram_fig2.py` | 전방 스테레오 3D 인지·칼만 필터·지연 보상 파이프라인 블록도 생성 | `fig2_pipeline.png` |
| `03_ms2_sgbm_eval_fig3.py` | MS² 주·야간 각 200프레임 OpenCV StereoSGBM 실측(Table 3), `1.4826×MAD` 교차 확인, 가우시안 실패율 비교 | `fig3_ms2_day_night.png` |

## 설치 및 실행

```bash
pip install -r requirements.txt

# 1. 몬테카를로 검증 및 Fig. 1 생성 (데이터셋 불필요)
python 01_monte_carlo_fig1.py

# 2. 파이프라인 블록도(Fig. 2) 생성 (데이터셋 불필요)
python 02_pipeline_diagram_fig2.py

# 3. MS2 실도로 주·야간 SGBM 실측 및 Fig. 3 생성
python 03_ms2_sgbm_eval_fig3.py
```

## MS² 데이터셋 준비 (`03_ms2_sgbm_eval_fig3.py` 실행용)

공식 저장소([UkcheolShin/MS2-MultiSpectralStereoDataset](https://github.com/UkcheolShin/MS2-MultiSpectralStereoDataset))에서 아래 두 시퀀스의 `sync_data`와 `proj_depth`만 내려받아 프로젝트 루트에 배치합니다.

```text
MS2dataset/
├── sync_data/
│   ├── _2021-08-13-16-08-46/   # 주간 (calib.npy, rgb/img_left, rgb/img_right)
│   └── _2021-08-13-21-58-13/   # 야간
└── proj_depth/
    ├── _2021-08-13-16-08-46/rgb/depth_filtered/
    └── _2021-08-13-21-58-13/rgb/depth_filtered/
```
