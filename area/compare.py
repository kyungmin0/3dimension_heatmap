"""Compare CP vs MBTP area consistency per track (paper Eq. 21-24), plus runtime.

No ground-truth areas exist, so — as in the paper — a method is better when the
same object's area varies less across consecutive frames.
"""

import argparse
import collections
import csv
import json
import math
import statistics as st
from pathlib import Path

METHODS = {'area_cp': 'CP', 'area_mbtp': 'MBTP', 'area_mbtp3d': 'MBTP-3D'}


def track_metrics(a):
    """MAE (21), CV (23), AFD (24) for one track's area sequence; plus scale-free AFD."""
    n, mean = len(a), sum(a) / len(a)
    mae = sum(abs(x - mean) for x in a) / n
    cv = math.sqrt(sum((x - mean) ** 2 for x in a) / n) / mean
    afd = sum(abs(a[i] - a[i - 1]) for i in range(1, n)) / (n - 1)
    return {'MAE': mae, 'CV': cv, 'AFD': afd, 'rAFD': afd / mean, 'mean': mean}


def parse_args():
    p = argparse.ArgumentParser(description='CP vs MBTP 면적 일관성 비교')
    p.add_argument('run', type=Path, help='estimate.py 결과 폴더 (areas.csv, timing.json)')
    p.add_argument('--min-len', type=int, default=15, help='비교에 쓸 트랙의 최소 프레임 수')
    p.add_argument('--keep-edge', action='store_true', help='화면 경계에 걸린 박스도 포함')
    return p.parse_args()


def main():
    args = parse_args()
    tracks = collections.defaultdict(list)
    with (args.run / 'areas.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['edge'] == '1' and not args.keep_edge:
                continue
            tracks[(r['view'], r['track_id'])].append(r)

    per_class = collections.defaultdict(lambda: collections.defaultdict(list))
    used = collections.Counter()
    for rows in tracks.values():
        rows.sort(key=lambda r: int(r['frame']))
        if len(rows) < args.min_len:
            continue
        seqs = {m: [float(r[m]) for r in rows] for m in METHODS}
        if any(not all(x > 0 and math.isfinite(x) for x in s) for s in seqs.values()):
            continue  # same tracks for every method
        cls = rows[0]['class_name']
        used[cls] += 1
        for m, s in seqs.items():
            for key in ('ALL', cls):
                per_class[key][m].append(track_metrics(s))

    report = {'min_len': args.min_len, 'exclude_edge': not args.keep_edge,
              'tracks_used': dict(used), 'metrics': {}}
    lines = [f"트랙 수: {dict(used)} (최소 {args.min_len}프레임, 경계 박스 "
             f"{'포함' if args.keep_edge else '제외'})", '']
    for key, by_m in per_class.items():
        lines += [f'### {key}', '',
                  '| 방법 | MAE (m²) | CV | AFD (m²) | rAFD | 평균 면적 중앙값 (m²) |',
                  '|---|---|---|---|---|---|']
        report['metrics'][key] = {}
        for m, label in METHODS.items():
            ms = by_m[m]
            agg = {k: st.mean(x[k] for x in ms) for k in ('MAE', 'CV', 'AFD', 'rAFD')}
            agg['median_area'] = st.median(x['mean'] for x in ms)
            report['metrics'][key][label] = agg
            lines.append(f"| {label} | {agg['MAE']:.3f} | {agg['CV']:.3f} | {agg['AFD']:.3f} | "
                         f"{agg['rAFD']:.3f} | {agg['median_area']:.2f} |")
        lines.append('')

    timing_path = args.run / 'timing.json'
    if timing_path.is_file():
        t = json.loads(timing_path.read_text())
        ms = t['ms']
        report['timing_ms'] = ms
        lines += ['### 처리 시간 (ms)', '', '| 단계 | ms |', '|---|---|']
        for k in ('decode+remap', 'detect+track', 'depth', 'area_total', 'frame_total',
                  'cp_per_box', 'mbtp_numba_per_box', 'mbtp_numpy_per_box', 'mbtp_python_per_box'):
            if k in ms:
                lines.append(f'| {k} | {ms[k]:.3f} |')
        lines += ['', f"화면 {len(t['views'])}개 × {t['view_size']}px, 깊이 모델 {t['depth_model']}, "
                      f"GPU {t['gpu']}, 프레임 {t['frames']}"]

    text = '\n'.join(lines)
    print(text)
    (args.run / 'compare.md').write_text(text + '\n', encoding='utf-8')
    (args.run / 'compare.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
