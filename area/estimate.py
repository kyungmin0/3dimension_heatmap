"""360° video -> pinhole views -> detect + BoT-SORT -> metric depth -> CP / MBTP areas.

Writes areas.csv (one row per tracked box per view per frame) and timing.json.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / 'tracking')]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime/ultralytics'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from equirect import VIEWS, make_views  # noqa: E402
from mbtp import corner_point_area, mbtp_area, mbtp_area_numpy, mbtp_area_python  # noqa: E402

FIELDS = ['frame', 'view', 'track_id', 'class_name', 'conf', 'x1', 'y1', 'x2', 'y2',
          'edge', 'dist', 'area_cp', 'area_mbtp', 'area_mbtp3d']
DEPTH_MODELS = {s: f'depth-anything/Depth-Anything-V2-Metric-Outdoor-{s}-hf'
                for s in ('Small', 'Base', 'Large')}


def parse_args():
    p = argparse.ArgumentParser(description='MBTP 면적 추정 (360° 영상)')
    p.add_argument('--source', required=True, help='360° 등장방형 영상')
    p.add_argument('--weights', default=str(ROOT / 'model/best.pt'))
    p.add_argument('--tracker', default=str(ROOT / 'tracking/botsort.yaml'))
    p.add_argument('--depth-model', default='Small', choices=DEPTH_MODELS)
    p.add_argument('--start', type=float, default=0, help='시작 시각(초)')
    p.add_argument('--duration', type=float, default=60, help='처리 길이(초)')
    p.add_argument('--views', nargs='+', default=list(VIEWS), choices=list(VIEWS))
    p.add_argument('--size', type=int, default=960, help='화면 하나의 크기(px)')
    p.add_argument('--fov', type=float, default=90.0, help='화면 화각(도)')
    p.add_argument('--depth-scale', default='auto',
                   help="깊이 보정 배율. auto = 화면 초점거리 / 학습 카메라 초점거리, 1 = 보정 안 함")
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--hood-y', type=float, default=0.68,
                   help='박스 중심이 화면 높이의 이 비율보다 아래면 제외 (차량 지붕 반사)')
    p.add_argument('--bench', type=int, default=50, help='Python/NumPy 속도 비교에 쓸 박스 수')
    p.add_argument('--vis-frame', type=int, default=None, help='이 프레임의 시각화 이미지 저장')
    p.add_argument('--out', type=Path, default=ROOT / 'runs/area')
    p.add_argument('--name', default='exp')
    return p.parse_args()


class Timer:
    def __init__(self):
        self.total, self.count = {}, {}

    def add(self, key, seconds, n=1):
        self.total[key] = self.total.get(key, 0.0) + seconds
        self.count[key] = self.count.get(key, 0) + n

    def ms(self):
        return {k: round(1000 * self.total[k] / max(self.count[k], 1), 3) for k in self.total}


# The Outdoor metric model was fine-tuned on Virtual KITTI 2 (fx = 725.0087 px at 1242x375),
# resized so the short side is 518 px. A monocular metric model judges distance from apparent
# size, so its depth scales with the focal length it assumes: for a camera with focal f_in
# (in model-input pixels) the true depth is predicted * f_in / F_TRAIN_IN.
F_TRAIN_IN = 725.0087 * 518 / 375


def load_depth(name, view_f, size, scale_arg):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    proc = AutoImageProcessor.from_pretrained(DEPTH_MODELS[name])
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODELS[name]).half().cuda().eval()
    probe = proc(images=[np.zeros((size, size, 3), np.uint8)], return_tensors='pt').pixel_values
    f_in = view_f * probe.shape[-1] / size
    scale = f_in / F_TRAIN_IN if scale_arg == 'auto' else float(scale_arg)

    @torch.inference_mode()
    def predict(images_bgr):
        rgb = [cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in images_bgr]
        x = proc(images=rgb, return_tensors='pt').pixel_values.half().cuda()
        d = model(pixel_values=x).predicted_depth[:, None].float() * scale
        d = torch.nn.functional.interpolate(d, size=(size, size), mode='bilinear', align_corners=False)
        return d[:, 0].cpu().numpy()

    return predict, scale


def camera_height(depth, f, cy, size, hood_y):
    """Height of the camera above the road ahead implied by the depth map (sanity check).

    Uses a central road patch of the front view between ~8° below the horizon and the hood.
    Y = (v - cy) / f * Z is the drop from the camera to that pixel.
    """
    v0, v1 = int(cy + f * 0.14), int(hood_y * size) - 10
    u0, u1 = int(size * 0.42), int(size * 0.58)
    if v1 <= v0:
        return float('nan')
    v = np.arange(v0, v1)[:, None]
    return float(np.median((v - cy) / f * depth[v0:v1, u0:u1]))


def main():
    args = parse_args()
    import torch
    from ultralytics import YOLO
    import legacy_acsh

    legacy_acsh.register()
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f'영상을 열 수 없습니다: {args.source}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(args.start * fps)
    n_frames = int(args.duration * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    views = make_views(w, h, args.size, args.fov, args.views)
    detectors = [YOLO(args.weights, task='detect') for _ in views]  # one tracker state per view
    depth_fn, depth_scale = load_depth(args.depth_model, views[0].f, args.size, args.depth_scale)
    heights, tracker_resets = [], []
    from ultralytics.trackers.basetrack import BaseTrack
    mbtp_area(np.ones((4, 4), np.float32), 0, 0, 4, 4, 1.0, 0.0, 0.0, False)  # JIT compile
    mbtp_area(np.ones((4, 4), np.float32), 0, 0, 4, 4, 1.0, 0.0, 0.0, True)

    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    timer, bench_boxes = Timer(), []
    S, margin = args.size, 2
    with (out_dir / 'areas.csv').open('w', newline='', encoding='utf-8') as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDS)
        writer.writeheader()
        for k in range(n_frames):
            t0 = time.perf_counter()
            ok, equi = cap.read()
            if not ok:
                break
            frame = first + k
            imgs = [v.render(equi) for v in views]
            t1 = time.perf_counter()
            timer.add('decode+remap', t1 - t0)

            results = []
            for det, img in zip(detectors, imgs):
                track = lambda: det.track(img, persist=True, tracker=args.tracker, imgsz=S,  # noqa: E731
                                          conf=args.conf, verbose=False)[0]
                try:
                    results.append(track())
                except np.linalg.LinAlgError:
                    # Ultralytics 8.3.0 Kalman filter can hit a non-positive-definite covariance.
                    # Reset only this view's tracker; keep the global ID counter so new IDs
                    # never reuse old ones (reset() would otherwise restart it at 0).
                    count = BaseTrack._count
                    det.predictor.trackers[0].reset()
                    BaseTrack._count = count
                    tracker_resets.append(frame)
                    results.append(track())
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            timer.add('detect+track', t2 - t1)

            depths = depth_fn(imgs)
            t3 = time.perf_counter()
            timer.add('depth', t3 - t2)
            if views[0].name == 'front':
                heights.append(camera_height(depths[0], views[0].f, views[0].cy, S, args.hood_y))

            vis = []
            for view, res, depth in zip(views, results, depths):
                boxes = res.boxes
                if boxes is None or boxes.id is None:
                    continue
                for (x1, y1, x2, y2), tid, cls, conf in zip(
                        boxes.xyxy.tolist(), boxes.id.int().tolist(),
                        boxes.cls.int().tolist(), boxes.conf.tolist()):
                    if (y1 + y2) / 2 > args.hood_y * S:
                        continue
                    b = (max(int(x1), 0), max(int(y1), 0), min(int(round(x2)), S), min(int(round(y2)), S))
                    if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                        continue
                    edge = b[0] < margin or b[1] < margin or b[2] > S - margin or b[3] > S - margin
                    cxb, cyb = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
                    rw, rh = max((b[2] - b[0]) // 10, 1), max((b[3] - b[1]) // 10, 1)
                    dist = float(np.median(depth[cyb - rh:cyb + rh + 1, cxb - rw:cxb + rw + 1]))

                    ta = time.perf_counter()
                    a_cp = corner_point_area(depth, b, view.f, view.cx, view.cy)
                    tb = time.perf_counter()
                    a_mb = mbtp_area(depth, *b, view.f, view.cx, view.cy, False)
                    tc = time.perf_counter()
                    a_mb3 = mbtp_area(depth, *b, view.f, view.cx, view.cy, True)
                    timer.add('cp_per_box', tb - ta)
                    timer.add('mbtp_numba_per_box', tc - tb)
                    if len(bench_boxes) < args.bench:
                        bench_boxes.append((depth.copy(), b, view.f, view.cx, view.cy))

                    writer.writerow({
                        'frame': frame, 'view': view.name, 'track_id': tid,
                        'class_name': res.names[cls], 'conf': round(conf, 4),
                        'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'edge': int(edge),
                        'dist': round(dist, 3), 'area_cp': round(a_cp, 5),
                        'area_mbtp': round(a_mb, 5), 'area_mbtp3d': round(a_mb3, 5)})
                    vis.append((view.name, b, tid, a_cp, a_mb))
            timer.add('area_total', time.perf_counter() - t3)
            timer.add('frame_total', time.perf_counter() - t0)

            if args.vis_frame == frame:
                save_vis(out_dir / f'vis_{frame}.jpg', imgs, depths, views, vis)
            if k % 300 == 0:
                print(f'{k}/{n_frames} frames', flush=True)

    for name, fn in (('mbtp_numpy_per_box', mbtp_area_numpy), ('mbtp_python_per_box', mbtp_area_python)):
        t = time.perf_counter()
        for d, b, f, cx, cy in bench_boxes:
            fn(d, b, f, cx, cy, False)
        timer.add(name, time.perf_counter() - t, len(bench_boxes))

    summary = {'source': args.source, 'start_frame': first, 'frames': k + 1, 'fps': fps,
               'views': args.views, 'view_size': S, 'fov': args.fov,
               'focal_px': views[0].f, 'depth_model': DEPTH_MODELS[args.depth_model],
               'depth_scale': depth_scale, 'tracker_reset_frames': tracker_resets,
               'camera_height_m': {'median': float(np.nanmedian(heights)),
                                   'p10': float(np.nanpercentile(heights, 10)),
                                   'p90': float(np.nanpercentile(heights, 90))} if heights else None,
               'weights': args.weights, 'gpu': torch.cuda.get_device_name(0),
               'ms': timer.ms(), 'boxes_timed': timer.count.get('mbtp_numba_per_box', 0)}
    (out_dir / 'timing.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary['ms'], indent=2))
    print(f'저장: {out_dir}')


def save_vis(path, imgs, depths, views, items):
    tiles = []
    for view, img, depth in zip(views, imgs, depths):
        img = img.copy()
        for name, (x1, y1, x2, y2), tid, a_cp, a_mb in items:
            if name != view.name:
                continue
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f'{tid} CP {a_cp:.2f} MBTP {a_mb:.2f}m2', (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
        col = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / 30), cv2.COLORMAP_TURBO)  # 0-30 m
        tiles.append(cv2.vconcat([img, col]))
    cv2.imwrite(str(path), cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()
