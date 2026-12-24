import os
import random
import shutil
from pathlib import Path

# 설정 경로
r'C:/Users/chsr1/runs/detect/detect_car_and_human-7/weights/best.pt'
image_dir = Path(r"C:/Users/chsr1/Downloads/soda10m.v1i.yolov8/train/images")
label_dir = Path(r"C:/Users/chsr1/Downloads/soda10m.v1i.yolov8/train/labels")
output_image_dir = Path(r"C:/Users/chsr1/Downloads/new_dataset/images")
output_label_dir = Path(r"C:/Users/chsr1/Downloads/new_dataset/labels")

output_image_dir.mkdir(parents=True, exist_ok=True)
output_label_dir.mkdir(parents=True, exist_ok=True)

# ⚠️ 주의: 외부 데이터셋에서 '사람(Person)'의 클래스 ID 번호를 확인해야 합니다 (보통 0 또는 1)
TARGET_CLASS_ID = 2  # 예시: 0번이 사람이라고 가정
SAMPLE_COUNT = 1000  # 추출할 최대 이미지 수
MIN_PERSON = 3

valid_samples = []

# 라벨 파일을 순회하며 특정 클래스가 포함된 파일 찾기
for label_path in label_dir.glob("*.txt"):
    with open(label_path, "r") as f:
        lines = f.readlines()
      
        target_count = 0
        
        for line in lines:
            class_id = int(line.strip().split()[0])
            if class_id == TARGET_CLASS_ID:
                target_count += 1  # 발견할 때마다 1씩 증가 (break 삭제)

        if target_count >= MIN_PERSON:
            # 대응되는 이미지 확장자 찾기 (jpg, png 등)
            image_name = label_path.stem
            for ext in [".jpg", ".png", ".jpeg"]:
                img_path = image_dir / f"{image_name}{ext}"
                if img_path.exists():
                    valid_samples.append((img_path, label_path))
                    break

print(f"조건을 만족하는 전체 이미지 수: {len(valid_samples)}")

# 목표 수만큼 무작위 샘플링 (전체 개수가 목표보다 적으면 모두 선택)
if len(valid_samples) > SAMPLE_COUNT:
  selected_samples = random.sample(valid_samples, SAMPLE_COUNT)
else:
  selected_samples = valid_samples

print(f"샘플링된 이미지 복사 중: {len(selected_samples)}개...")

# 새 폴더로 이미지와 라벨 복사
for img_p, lbl_p in selected_samples:
  shutil.copy(img_p, output_image_dir / img_p.name)
  shutil.copy(lbl_p, output_label_dir / lbl_p.name)

print("샘플링 및 데이터셋 구축 완료!")