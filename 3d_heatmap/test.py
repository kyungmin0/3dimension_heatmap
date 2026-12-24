import cv2
import numpy as np
from ultralytics import YOLO

# 1. YOLOv8 모델만 로드 (DAP 모델은 이미 .npy를 뽑았으므로 불필요)
MODEL_PATH = r'C:/Users/chsr1/runs/detect/detect_car_and_human-13/weights/best_int8.onnx'
yolo_model = YOLO(MODEL_PATH, task='detect')

# 2. 같은 장면을 찍은 '원본 컬러 이미지'와 '미리 뽑아둔 .npy 파일' 준비
orig_img_path = r"C:/Users/chsr1/data/frame_0942.jpg"          # 원본 컬러 이미지 경로
npy_path = r"C:/Users/chsr1/DAP/test_output/depth_npy/000005.npy"    # 해당 이미지로 생성된 .npy 경로

img_bgr = cv2.imread(orig_img_path)
metric_depth_map = np.load(npy_path) * 100.0     # 0~1 정규화 값을 미터(m) 단위로 변환

# 3. 원본 이미지 해상도와 .npy 배열 크기가 다를 경우를 대비해 동기화
orig_h, orig_w = img_bgr.shape[:2]
if metric_depth_map.shape != (orig_h, orig_w):
    metric_depth_map = cv2.resize(metric_depth_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

# 4. YOLOv8으로 원본 이미지에서 객체 탐지 후, .npy에서 해당 위치의 거리 조회
results = yolo_model(img_bgr)[0]

for box in results.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    cls_name = yolo_model.names[int(box.cls[0])]
    conf = float(box.conf[0])

    # 박스 중앙 50% 영역의 거리값 중 중앙값(Median) 추출
    box_w, box_h = x2 - x1, y2 - y1
    cx1, cy1 = x1 + int(box_w * 0.25), y1 + int(box_h * 0.25)
    cx2, cy2 = x2 - int(box_w * 0.25), y2 - int(box_h * 0.25)

    roi_depth = metric_depth_map[max(0, cy1):max(1, cy2), max(0, cx1):max(1, cx2)]
    distance_m = float(np.median(roi_depth))

    # 결과 그리기
    label = f"{cls_name} {conf:.2f}: {distance_m:.2f}m"
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img_bgr, label, (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    print(f"탐지: {cls_name} -> 거리: {distance_m:.2f} m")

cv2.imwrite(r"C:/Users/chsr1/project/3d_heatmap/combine/combined_result_000001.jpg", img_bgr)
print("✅ 결합 결과 저장 완료: combine/combined_result_000001.jpg")