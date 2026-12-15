# Automotive Stereo Depth Uncertainty Analysis

**자율주행 스테레오 비전의 깊이 불확실성 전파: 이론·시뮬레이션과 실도로 SGBM 실측 비교**  
(전남대학교 기계공학부 지능형자동차 보고서 실험 및 시각화 코드)

## 구성 파일

| 파일 | 설명 | 대응 표 / 그림 |
| :--- | :--- | :--- |
| `01_monte_carlo_fig1.py` | 10^6회 깊이 / 2×10^5회 속도 몬테카를로 검증, 조건별 분기 거리 `D_c` 계산 | Table 2, Table 4, Fig. 1 |
| `02_pipeline_diagram_fig2.py` | 전방 스테레오 3D 인지·칼만 필터·지연 보상 파이프라인 블록도 생성 | Fig. 2 |
| `03_ms2_sgbm_eval_fig3.py` | MS² 주·야간 각 200프레임 OpenCV SGBM 실측, `1.4826×MAD` 교차 확인, 가우시안 실패율 대조 | Table 3, Fig. 3 |
| `04_temporal_corr_and_design.py` | MS² 타임스탬프(9.9 Hz) 확인, 연속 100프레임 시간 상관(`ρ_1..ρ_10`), AR(1) 단일 점·객체 평균 `D_c` 및 거리 분기점 계산 | Table 4, Sec. 3.1, 4.1–4.3 |
| `05_filter_tradeoff_and_vmax.py` | SGBM 4단계 필터 강도별 실패율·커버리지 교환 실측, 정지거리 5%/10% 기준 최대 허용 속도(`v_max`) 및 필요 광학계(`fB_req`) 계산 | Table 5, Table 6, Sec. 4.3 |

## 설치 및 실행

```bash
pip install -r requirements.txt

# 1. 몬테카를로 검증 및 Fig. 1 생성 (데이터셋 불필요)
python 01_monte_carlo_fig1.py

# 2. 파이프라인 블록도(Fig. 2) 생성 (데이터셋 불필요)
python 02_pipeline_diagram_fig2.py

# 3. MS2 실도로 주·야간 SGBM 실측 및 Fig. 3 생성
python 03_ms2_sgbm_eval_fig3.py

# 4. 연속 100프레임 시간 상관 분석 및 AR(1) 분기 거리 계산
python 04_temporal_corr_and_design.py

# 5. SGBM 필터링-커버리지 교환 실측 및 속도별 설계 판정(v_max, fB_req) 계산
python 05_filter_tradeoff_and_vmax.py
```

## MS² 데이터셋 배치 (`03`~`05` 실행용)

공식 저장소([UkcheolShin/MS2-MultiSpectralStereoDataset](https://github.com/UkcheolShin/MS2-MultiSpectralStereoDataset))에서 아래 두 시퀀스의 `sync_data`와 `proj_depth`를 내려받아 프로젝트 루트에 배치합니다.

```text
MS2dataset/
├── sync_data/
│   ├── _2021-08-13-16-08-46/   # 주간 (calib.npy, rgb/img_left, rgb/img_right, rgb/img_left_timestamp.txt)
│   └── _2021-08-13-21-58-13/   # 야간
└── proj_depth/
    ├── _2021-08-13-16-08-46/rgb/depth_filtered/
    └── _2021-08-13-21-58-13/rgb/depth_filtered/
```
