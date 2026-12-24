# 360° Real-time 3D Dynamic Risk Heatmap & VRP Routing Engine

360도 전방위 파노라마(ERP) 영상에서 차량 및 보행자를 실시간으로 탐지·추적하고, 단안 깊이 추정(DAP)과 시계열 예측(Kalman Filter)·밀집도 군집화(DBSCAN)를 결합해 **동적 위험도 히트맵**을 생성하는 인지(Perception) 엔진입니다.  
향후 GPS/IMU 기반 **전역 매핑(Global Mapping)**을 거쳐 DRT(수요응답형 교통) 차량의 **VRP(다중 목적지 경로 최적화) 위험 가중치 산출**에 연동하는 것을 목표로 합니다.

---

## 📌 프로젝트 배경 및 목적
* **사각지대 및 이면도로 병목 문제 해결:** 기존 내비게이션이 반영하지 못하는 골목길·이면도로의 국지적 병목(불법 주정차, 보행자 밀집)과 전방위 사각지대 위험을 실시간으로 감지합니다.
* **선제적 인명사고 예방:** 360도 반경 40~45m 내 객체의 현재 위치뿐만 아니라 미래 궤적($T+1$)을 예측하여, 보행자와 차량의 충돌 위험 구역을 사전에 식별합니다.
* **DRT/VRP 경로 최적화 기반 마련:** 산출된 위험 밀집도 데이터를 정량적 비용(Risk Weight)으로 변환해 안전한 우회 경로 탐색에 활용합니다.

---

## 🏗️ 시스템 아키텍처
```text
[360° ERP Panoramic Video Frames]
       │
       ├──► (Training) ACSH-YOLOv8 (Car & Human Detection)
       │         ├──► Custom BoT-SORT (360° Re-ID & Clean ID Mapping)
       │         └──► Bbox (x, y), Confidence, ID
       │
       └──► (Frozen) DAP (Depth Anything Panorama)
                 └──► Metric Depth Map / Distance (z)
       │
       ▼
[Dynamic Risk Modeling: heatmap_engine.py]
  • ObjectKalman3D: 3D 위치 스무딩 및 T+1 미래 궤적 예측
  • DBSCAN Clustering: 반경 2.5m 위험 밀집 구역(Danger Zone) 추출
       │
       ▼
[3D Dynamic Risk Heatmap Visualization (1920x640 Side-by-Side)]
  • 좌측: 360° 객체 추적 및 거리(m) 표시 화면
  • 우측: 자차 중심 2.5D/3D 투시 등고선 위험도 히트맵
       │
       ▼ (Roadmap)
[Global Mapping (GPS/IMU + OSM Link Matching)] ──► [VRP Path Optimization]
```

---

## ✨ 주요 기능 및 구현 내용

1. **ACSH-YOLOv8 기반 360° 객체 탐지**
   * `ACmix` 모듈(`C2f_ACmix`)이 결합된 커스텀 YOLOv8 가중치(`best.pt`)를 로드해 차량 및 보행자를 탐지합니다.
   * 원거리/미세 노이즈 오탐지를 줄이기 위해 추론 해상도(`960`), 신뢰도 임계값(`CONF=0.35`), 최소 바운딩 박스 크기 필터(`25x25px` 이상)를 적용했습니다.

2. **360° 맞춤형 Custom BoT-SORT 추적**
   * 파노라마 왜곡 및 가려짐으로 인한 ID 스위칭 폭주를 억제하기 위해 `custom_botsort.yaml`을 최적화했습니다.
   * `gmc_method: None`(왜곡 구간 옵티컬 플로우 오보정 방지), `track_buffer: 150`(5초 유지), `new_track_thresh: 0.65`, `appearance_thresh: 0.45` 적용 및 화면 표시용 순차 ID 매핑(`clean_id`)을 구현했습니다.

3. **DAP 기반 실시간 Metric Depth 추정**
   * `.npy` 파일 저장 없이 메모리 내에서 즉시 `torch.amp.autocast(float16)`으로 추론하여 실시간 미터(m) 단위 거리 맵을 반환합니다.

4. **Kalman Filter($T+1$ 예측) & DBSCAN 위험 군집화 (`heatmap_engine.py`)**
   * 개별 `clean_id`마다 6차원 상태 벡터 $[X, Y, Z, v_x, v_y, v_z]^T$ 칼만 필터를 부여해 노이즈를 제거하고 향후 1.5초 뒤의 예상 궤적을 추출합니다.
   * 현재 위치와 미래 예측 궤적에 `DBSCAN(eps=2.5, min_samples=2)`을 적용해 위험 밀집 구역(`Danger Zone`)을 정의하고 가중치를 증폭합니다.

5. **통합 대시보드 출력 및 영상 저장**
   * `integration.py` 실행 시 360° 추적 영상(`1280x640`)과 3D 등고선 히트맵(`640x640`)을 좌우로 병합(`1920x640`)하여 실시간 출력 및 `.mp4` 파일로 저장합니다.

---

## 📂 디렉터리 구조
```text
3d_heatmap/
├── integration.py          # 전체 실시간 파이프라인 실행 및 통합 영상 저장
├── heatmap_engine.py       # Kalman Filter(T+1), DBSCAN, 3D 투시 히트맵 엔진
├── custom_botsort.yaml     # 360° 파노라마 환경 최적화 BoT-SORT 설정 파일
├── main.py                 # ACmix, C2f_ACmix 커스텀 모듈 정의
└── result/
    └── VID6_3d_combined.mp4  # 병합 결과 영상 출력 경로
```

---

## ⚙️ 실행 환경 및 설치

* **OS / Env:** Windows, Anaconda (`maze_env`), CUDA GPU
* **주요 라이브러리:** `PyTorch`, `ultralytics`, `opencv-python`, `numpy`

```bash
# 필수 패키지 설치
pip install ultralytics opencv-python numpy
```

> **참고 (Windows 환경 DLL 충돌 방지):** `integration.py` 최상단에 `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"`가 포함되어 있습니다.

---

## 🚀 실행 방법

1. `integration.py` 상단의 경로 변수를 본인 환경에 맞게 수정합니다.
   * `MODEL_PATH`: 학습된 `ACSH-YOLOv8` 가중치(`.pt`) 경로
   * `DAP_ROOT` / `DAP_CONFIG_PATH`: DAP 레포지토리 및 `infer.yaml` 경로
   * `CUSTOM_TRACKER_PATH`: `custom_botsort.yaml` 경로
   * `INPUT_PATH` / `OUTPUT_PATH`: 입력 360° 영상 및 출력 `.mp4` 경로

2. 파이프라인 실행:
```bash
python integration.py
```
* 종료하려면 OpenCV 창이 활성화된 상태에서 `q` 키를 누릅니다.

---

## 🗺️ 프로젝트 로드맵
- [x] **Phase 1:** `ACSH-YOLOv8` + `DAP` + `Custom BoT-SORT` 실시간 통합 파이프라인 구축
- [x] **Phase 2:** `Kalman Filter(T+1)` + `DBSCAN` 기반 3D 동적 히트맵 엔진 구현 및 좌우 병합 저장
- [ ] **Phase 3 (Global Mapping):** 자차 GPS/IMU(위도·경도·방위각) 연동을 통한 로컬 $(X, Z)$ $\rightarrow$ 전역 좌표 변환 및 OSM 도로망(`osmnx`) 매핑
- [ ] **Phase 4 (VRP Routing):** 도로 구간별 `risk_score`를 비용 함수에 반영한 DRT 우회 경로 최적화 연동
- [ ] **Phase 5:** 전체 응답 지연 시간(Latency) 측정 및 성과발표회 포스터/데모 영상 정리
