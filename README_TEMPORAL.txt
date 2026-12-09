VH-T64 V4 Temporal Filter Trial (V5 filter patch)
Experimental, not validated as an elderly safety system.
Base: VH-T64_LowFPS_V4 plus Endpoint Trial; endpoint_recovery.py included for compatibility with clean V4.
Files: ai/t64/decision.py, ai/t64/temporal_filter.py, ai/t64/endpoint_recovery.py, tests/test_temporal_filter.py.
No weights/preprocessing, web, hardware, .env, database or virtualenv changes.
Modes VH_FALL_FILTER=legacy (default, preserves former behavior), review (new filter logs only, existing behavior remains), trial (new filter is sole confirmation gate; can create actual alarms in live mode).
Set VH_ENDPOINT_RECOVERY=off with new modes. VH_TRACE_FILTER=1 prints VH_FILTER and rejected-pose VH_POSE logs.
Algorithm: two stable observed upright poses, rapid same-side torso descent plus rotation/foreshortening and corroboration; no intermediate pose required; >=2 real down observations and >=2 fresh scores above current threshold, separated >=0.25s, within 2.5s; window 8s. Gaps >1s and identity resets invalidate evidence. Short missing pose AFTER witnessed transition clears high hits but preserves candidate within bound. No confirmation solely from score, predicted boxes, or unscored replay. Re-arm after stable observed upright recovery. Geometry thresholds are experimental.
Classifier still requires >=8 visible joints, >=1 visible hip, >=5 accepted poses. Logs diagnose failed pose quality. An intentionally fast lie may be indistinguishable from a fall. Poor poses, camera motion, track changes, falls without upright baseline can still be missed. Use offline video first; no GPIO/email in evaluator. Legacy review may still emit old alarms if run live.
Local tests: 61 passed (synthetic; command below). Full ONNX, actual tracking pipeline and Flask/hardware not tested locally: onnxruntime/LAP/Flask missing.
python -m pytest -q tests/test_temporal_filter.py tests/test_motion_filter.py tests/test_fall_event_memory.py tests/test_frame_buffer.py tests/test_optical_tracker.py tests/test_endpoint_recovery.py tests/test_event_integration.py tests/test_fall_v3.py tests/test_low_fps.py
On Pi run python -m pytest -q and preflight. Expected 84 tests if base 69 plus 15 new; clean V4 with no earlier endpoint tests has 78. Verify count from pytest rather than relying on estimate.
Offline trial: VH_FALL_FILTER=trial VH_ENDPOINT_RECOVERY=off VH_TRACE_FILTER=1 VH_LOW_FPS=1 python scripts/evaluate_fall_video.py video.mp4 --threads 4 --sample-fps 1.5 --csv temporal_trial.csv
Use unique CSV paths. Test consented fall and nonfall clips before considering live trial.
