"""Render MBTP results (areas.csv) onto the four perspective views as a 2x2 video."""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from equirect import make_views  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREY = (160, 160, 160)


def parse_args():
    p = argparse.ArgumentParser(description='MBTP 결과 영상 생성')
    p.add_argument('run', type=Path, help='estimate.py 결과 폴더 (areas.csv, timing.json)')
    p.add_argument('--source', default=None, help='원본 360° 영상 (기본: timing.json에 기록된 경로)')
    p.add_argument('--tile', type=int, default=720, help='화면 하나의 출력 크기(px)')
    p.add_argument('--start', type=int, default=None, help='시작 프레임 (기본: 처리 구간 처음)')
    p.add_argument('--end', type=int, default=None, help='끝 프레임 (포함하지 않음)')
    p.add_argument('--no-cp', action='store_true', help='CP 면적은 표시하지 않음')
    p.add_argument('--out', type=Path, default=None, help='기본: <run>/mbtp.mp4')
    return p.parse_args()


def color(track_id):
    bgr = cv2.cvtColor(np.uint8([[[(track_id * 47) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr[0, 0])


def label(img, text, x, y, fg, bg, scale):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), bg, -1)
    cv2.putText(img, text, (x + 2, y - 3), FONT, scale, fg, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    meta = json.loads((args.run / 'timing.json').read_text())
    rows = collections.defaultdict(list)
    with (args.run / 'areas.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows[(int(r['frame']), r['view'])].append(r)

    cap = cv2.VideoCapture(args.source or meta['source'])
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.source or meta['source']}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first, last = meta['start_frame'], meta['start_frame'] + meta['frames']
    start = max(args.start if args.start is not None else first, first)
    end = min(args.end if args.end is not None else last, last)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    # Render views at output size directly; boxes are in view_size coordinates.
    T, S = args.tile, meta['view_size']
    views = make_views(w, h, T, meta['fov'], meta['views'])
    k = T / S
    cols = 2 if len(views) > 1 else 1
    grid_rows = (len(views) + cols - 1) // cols
    out = args.out or args.run / 'mbtp.mp4'
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), meta['fps'], (T * cols, T * grid_rows))
    scale = 0.45 * T / 720

    for frame in range(start, end):
        ok, equi = cap.read()
        if not ok:
            break
        tiles = []
        for view in views:
            img = view.render(equi)
            for r in rows.get((frame, view.name), ()):
                tid, edge = int(r['track_id']), r['edge'] == '1'
                c = GREY if edge else color(tid)
                x1, y1, x2, y2 = (int(int(r[key]) * k) for key in ('x1', 'y1', 'x2', 'y2'))
                cv2.rectangle(img, (x1, y1), (x2, y2), c, 1 if edge else 2)
                text = f"{tid} {float(r['area_mbtp']):.2f}m2"
                if not args.no_cp:
                    text += f" (CP {float(r['area_cp']):.2f})"
                label(img, text, x1, y1, (0, 0, 0), c, scale)
            cv2.putText(img, view.name, (10, int(28 * T / 720)), FONT, 0.8 * T / 720,
                        (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        while len(tiles) < cols * grid_rows:
            tiles.append(np.zeros_like(tiles[0]))
        grid = cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        legend = f'frame {frame}  |  ID MBTP area (CP area)  |  grey = cut by view edge (excluded)'
        if args.no_cp:
            legend = f'frame {frame}  |  ID MBTP area  |  grey = cut by view edge (excluded)'
        label(grid, legend, 0, grid.shape[0] - 2, (255, 255, 255), (40, 40, 40), 0.55 * T / 720)
        writer.write(grid)
        if (frame - start) % 600 == 0:
            print(f'{frame - start}/{end - start}', flush=True)

    writer.release()
    print(f'저장: {out}')


if __name__ == '__main__':
    main()
