#!/usr/bin/env python3
"""Profile original ONNX models, without web, alerts or hardware."""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2, choices=range(1,9))
    parser.add_argument('--runs', type=int, default=12)
    args = parser.parse_args()
    if not 3 <= args.runs <= 200:
        parser.error('--runs must be 3..200')
    import cv2
    import numpy as np
    from ai.integrity import verify_weights
    from ai.t64.inference import Vision, FallClassifier
    from ai.t64.check import check
    cv2.setNumThreads(1)
    verify_weights()
    vision, clf = Vision(args.threads), FallClassifier(args.threads)
    check(vision, clf)
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (480,640,3), dtype=np.uint8)
    box = np.array([120,60,450,440], dtype=np.float32)
    sample = rng.uniform(10,200,(64,17,3)).astype(np.float32)
    sample[:,:,2] = .8
    timings = {name: [] for name in ('YOLOX','RTMPose','FSACNN','TOTAL')}
    for i in range(args.runs+2):
        total = time.perf_counter()
        for name, fn in [('YOLOX',lambda:vision.detections(frame)),('RTMPose',lambda:vision.keypoints(frame,box)),('FSACNN',lambda:clf.probability(sample))]:
            start = time.perf_counter()
            fn()
            if i>=2: timings[name].append((time.perf_counter()-start)*1000)
        if i>=2: timings['TOTAL'].append((time.perf_counter()-total)*1000)
    for name, values in timings.items():
        print(f'{name:8s}: median={np.median(values):.1f} ms p90={np.percentile(values,90):.1f} ms')
    print(f'Estimated serial 1-person model throughput: {1000/np.median(timings["TOTAL"]):.2f} FPS (not live FPS)')
    print('Synthetic image timings only; no assessment of detection accuracy.')

if __name__ == '__main__':
    main()
