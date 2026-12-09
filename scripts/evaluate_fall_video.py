#!/usr/bin/env python3
"""Offline real-model pipeline diagnostic. No GPIO, database, email or web.
Use only consented recordings. CSV contains model outputs, not ground truth.
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=.85)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--sample-fps', type=float, default=0,
                        help='0: all frames; otherwise simulate inference cadence, with capture history')
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not 1 <= args.threads <= 8 or not 0 <= args.sample_fps <= 120:
        parser.error('Invalid threshold, threads, or sample FPS')
    import cv2
    from ai.pipeline import Pipeline
    from services.frame_buffer import FrameBuffer
    pipe = Pipeline(args.threads)
    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            raise OSError(f'Cannot open video: {args.video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Video FPS unavailable')
        buffer = FrameBuffer(seconds=3, max_frames=90)
        idx = processed = falls = 0
        events = set()
        next_time = 0.
        start = time.perf_counter()
        fields = ['frame','seconds','track_id','label','model_probability','event_probability',
                  'confidence','predicted','box_source','reason','replay_count','roi_count','latency_ms','historical_confirmation','det_count','pose_only_count','pose_replay_count']
        with args.csv.open('x', newline='', encoding='utf-8-sig') as out:
            writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = idx / fps  # Fixed-FPS approximation; not wall-clock inference time.
                buffer.append(t, frame)
                idx += 1
                if t + 1e-8 < next_time:
                    continue
                if args.sample_fps:
                    next_time += 1 / min(args.sample_fps, fps)
                begin = time.perf_counter()
                people = pipe.process(frame, args.threshold, t,
                                      history=buffer.snapshot(start=t-1.5,end=t))
                processed += 1
                latency = round((time.perf_counter()-begin)*1000,2)
                rows = [(p, True) for p in pipe.pending_falls] + [(p, False) for p in people]
                if not rows:
                    rows = [({'label': pipe.state}, False)]
                for p, historical in rows:
                    if p.get('label') == 'FALL' and not p.get('predicted'):
                        falls += 1
                        events.add(p.get('id'))
                    writer.writerow(dict(p, frame=idx-1, seconds=round(t,4), track_id=p.get('id'),
                                         replay_count=pipe.replay_count, roi_count=pipe.roi_count,
                                         latency_ms=latency, historical_confirmation=historical, det_count=pipe.det_count,
                                         pose_only_count=pipe.pose_only_count, pose_replay_count=pipe.pose_replay_count))
        if not processed:
            raise RuntimeError('Video has no decodable frames')
        print(f'capture_frames={idx} inference_calls={processed} wall_seconds={time.perf_counter()-start:.2f}')
        print(f'fall_observations={falls} distinct_ids_with_fall={len(events)} (NOT event count or accuracy)')
        print(f'CSV: {args.csv}')
    finally:
        cap.release()


if __name__ == '__main__':
    main()
