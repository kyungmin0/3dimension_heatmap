import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import sys
import yaml
import numpy as np
import torch
import torch.nn as nn
from main import ACmix, C2f_ACmix
from heatmap_engine import Dynamic3DHeatmapEngine
from ultralytics import YOLO

# 커스텀 모듈 등록 (YOLO 모델 로드용)
main_module = sys.modules["__main__"]
setattr(main_module, "ACmix", ACmix)
setattr(main_module, "C2f_ACmix", C2f_ACmix)

# DAP 레포지토리 경로 등록 및 모델 생성 함수 임포트
DAP_ROOT = r"C:/Users/chsr1/DAP"
if DAP_ROOT not in sys.path:
    sys.path.append(DAP_ROOT)

from networks.models import make

# ============================================================
# 1. 경로 설정
# ============================================================
MODEL_PATH = r'C:/Users/chsr1/runs/detect/detect_car_and_human-13/weights/best.pt'
DAP_CONFIG_PATH = r"C:/Users/chsr1/DAP/config/infer.yaml"
CUSTOM_TRACKER_PATH = r"C:/Users/chsr1/project/3d_heatmap/custom_botsort.yaml"

INPUT_PATH = r'C:/Users/chsr1/project/3D_video/VID1.mp4'
OUTPUT_PATH = r'C:/Users/chsr1/project/3d_heatmap/result/VID1_3d_combined.mp4'

# ============================================================
# 2. DAP 모델 로드 및 실시간 추론 함수
# ============================================================
def load_dap_model(config_path):
    os.chdir(DAP_ROOT)
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    weights_dir = config["load_weights_dir"]
    if not os.path.isabs(weights_dir):
        weights_dir = os.path.join(DAP_ROOT, weights_dir)
    model_path = os.path.join(weights_dir, "model.pth")

    print(f"🔹 DAP 가중치 로드 중: {model_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(model_path, map_location=device)

    m = make(config["model"])
    if any(k.startswith("module") for k in state.keys()):
        m = nn.DataParallel(m)

    m = m.to(device)
    m_state = m.state_dict()
    m.load_state_dict({k: v for k, v in state.items() if k in m_state}, strict=False)
    m.eval()
    print("✅ DAP 모델 로드 완료")
    return m, device


def infer_dap_raw(model, device, img_bgr_u8: np.ndarray, max_width: int = 1024) -> np.ndarray:
    orig_h, orig_w = img_bgr_u8.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2RGB)

    if max_width > 0 and orig_w > max_width:
        scale = max_width / orig_w
        new_h = int(orig_h * scale)
        img_input = cv2.resize(img_rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_input = img_rgb

    img_float = img_input.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_float.transpose(2, 0, 1)).unsqueeze(0).to(device)

    use_amp = device == "cuda"
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        outputs = model(tensor)
        if isinstance(outputs, dict) and "pred_depth" in outputs:
            if "pred_mask" in outputs:
                mask = (1 - outputs["pred_mask"]) > 0.5
                outputs["pred_depth"][~mask] = 1.0
            pred = outputs["pred_depth"][0].detach().cpu().squeeze().numpy()
        else:
            pred = outputs[0].detach().cpu().squeeze().numpy()

    metric_depth = pred.astype(np.float32) * 100.0
    if metric_depth.shape != (orig_h, orig_w):
        metric_depth = cv2.resize(metric_depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    return metric_depth


# ============================================================
# 3. 360도 파노라마 3D 좌표 변환 함수
# ============================================================
def info_3d(bbox, depth_map, width, height):
    x1, y1, x2, y2 = map(int, bbox)
    box_w, box_h = x2 - x1, y2 - y1

    cx1, cy1 = x1 + int(box_w * 0.25), y1 + int(box_h * 0.25)
    cx2, cy2 = x2 - int(box_w * 0.25), y2 - int(box_h * 0.25)

    roi = depth_map[max(0, cy1):min(height, cy2), max(0, cx1):min(width, cx2)]
    if roi.size == 0:
        return None

    distance = float(np.median(roi))

    u_c, v_c = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    theta = (u_c / width - 0.5) * 2 * np.pi
    phi = (0.5 - v_c / height) * np.pi

    X = distance * np.cos(phi) * np.sin(theta)
    Y = distance * np.sin(phi)
    Z = distance * np.cos(phi) * np.cos(theta)

    return distance, X, Y, Z


# ============================================================
# 4. 모델 초기화 및 실시간 영상 처리 실행
# ============================================================
yolo_model = YOLO(MODEL_PATH, task='detect')
dap_model, device = load_dap_model(DAP_CONFIG_PATH)

IMG_SIZE = 960
CONF = 0.35
DEVICE = 0

cap = cv2.VideoCapture(INPUT_PATH)
if not cap.isOpened():
    print("영상을 열 수 없습니다.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 좌우 병합 출력 및 저장 해상도 설정 (왼쪽: 1280x640 추적 영상, 오른쪽: 640x640 3D 히트맵)
TRACK_W, TRACK_H = 1280, 640
HEATMAP_W, HEATMAP_H = 640, 640
COMBINED_W, COMBINED_H = TRACK_W + HEATMAP_W, TRACK_H  # 1920 x 640

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (COMBINED_W, COMBINED_H))

id_display_map = {}
next_clean_id = 1
heatmap_engine = Dynamic3DHeatmapEngine(fps=fps, range_m=45.0, grid_size=400)

while True:
    ret, frame = cap.read()
    if not ret:
        print("영상 처리가 완료되었습니다.")
        break

    # [1] ACSH-YOLOv8 + BoT-SORT 추적
    results = yolo_model.track(
        source=frame,
        imgsz=IMG_SIZE,
        conf=CONF,
        device=DEVICE,
        persist=True,
        tracker=CUSTOM_TRACKER_PATH,
        verbose=False
    )

    # [2] DAP 실시간 거리 맵 추론
    metric_depth_map = infer_dap_raw(dap_model, device, frame, max_width=1024)

    # [3] 탐지 결과 파싱 및 화면 그리기
    annotated_frame = frame.copy()
    boxes = results[0].boxes
    frame_objects = []

    if boxes is not None and len(boxes) > 0:
        xyxys = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().tolist()
        clss = boxes.cls.int().cpu().tolist()
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(xyxys)

        font_scale = max(1.0, width / 1600.0)
        thickness = max(2, int(font_scale * 2))

        for box, track_id, conf, cls_id in zip(xyxys, track_ids, confs, clss):
            x1, y1, x2, y2 = map(int, box)
            if (x2 - x1) < 25 or (y2 - y1) < 25:
                continue

            result_3d = info_3d(box, metric_depth_map, width, height)
            if result_3d is None:
                continue

            distance, X, Y, Z = result_3d
            cls_name = yolo_model.names[cls_id]

            if track_id != -1:
                if track_id not in id_display_map:
                    id_display_map[track_id] = next_clean_id
                    next_clean_id += 1
                clean_id = id_display_map[track_id]

                frame_objects.append({
                    'id': clean_id,
                    'cls': cls_name,
                    'pos': (X, Y, Z)
                })

                hue = int((clean_id * 137.508) % 180)
                hsv_color = np.uint8([[[hue, 230, 240]]])
                bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
                color = (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))
                id_str = f"ID:{clean_id}"
            else:
                color = (0, 255, 0)
                id_str = "ID:-"

            label = f"{cls_name} {id_str} ({conf:.2f}) {distance:.1f}m"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness + 1)

            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            label_y1 = max(0, y1 - text_h - baseline - 6)
            label_y2 = max(text_h + baseline + 6, y1)

            cv2.rectangle(
                annotated_frame,
                (x1, label_y1),
                (x1 + text_w + 8, label_y2),
                color,
                -1
            )

            brightness = color[0] * 0.114 + color[1] * 0.587 + color[2] * 0.299
            text_color = (0, 0, 0) if brightness > 140 else (255, 255, 255)

            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, label_y2 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA
            )

    # [4] 3D 동적 히트맵 생성 및 좌우 병합(Side-by-Side) 렌더링
    heatmap_3d_img, danger_zones = heatmap_engine.update_and_render(frame_objects)

    left_view = cv2.resize(annotated_frame, (TRACK_W, TRACK_H))
    right_view = cv2.resize(heatmap_3d_img, (HEATMAP_W, HEATMAP_H))
    combined_frame = np.hstack((left_view, right_view))

    # 통합 화면 실시간 출력 및 파일 저장
    cv2.imshow("3D Perception & Dynamic Risk Heatmap", combined_frame)
    out.write(combined_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("사용자가 종료했습니다.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"통합 결과 영상 저장 완료: {OUTPUT_PATH}")