"""Visual features: cuts, motion, brightness/contrast and face presence.

Every frame is decoded with its presentation timestamp, so cut times remain
correct for variable-frame-rate video. Cut detection follows the idea of
PySceneDetect's AdaptiveDetector (frame HSV difference relative to its
neighbours), with a shorter minimum shot length for fast montage edits.
Known limits: flashes may be counted as cuts; slow dissolves may be missed.
"""
from __future__ import annotations

from functools import lru_cache

import av
import cv2
import numpy as np
from huggingface_hub import hf_hub_download

from src.extract.common import INTERIM, N_FRAMES, sample_frames, video_file

SMALL_WIDTH = 160
ADAPTIVE_RATIO, MIN_SCORE, WINDOW, MIN_SHOT_S = 3.0, 15.0, 2, 0.2
MOTION_STEP_S = 0.1
FACE_WIDTH, FACE_SCORE = 480, 0.8


def detect_cuts(times: np.ndarray, scores: np.ndarray, ratio: float = ADAPTIVE_RATIO,
                min_score: float = MIN_SCORE, min_shot_s: float = MIN_SHOT_S) -> np.ndarray:
    """Cut times. scores[i] is the change from frame i-1 to i (scores[0] = 0).

    Parameters default to the production values; other values are only for
    sensitivity checks (src/labeling/validate_cuts.py).
    """
    n = len(scores)
    candidates = []
    for i in range(1, n):
        around = np.r_[scores[max(1, i - WINDOW):i], scores[i + 1:i + 1 + WINDOW]]
        base = around.mean() if len(around) else 0.0
        if scores[i] >= min_score and scores[i] >= ratio * base:
            candidates.append(i)
    kept: list[int] = []
    for i in sorted(candidates, key=lambda j: -scores[j]):  # strongest wins within min_shot_s
        if times[i] - times[0] >= min_shot_s and all(abs(times[i] - times[j]) >= min_shot_s for j in kept):
            kept.append(i)
    return times[sorted(kept)]


@lru_cache(maxsize=1)
def _face_detector():
    model = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    return cv2.FaceDetectorYN.create(model, "", (FACE_WIDTH, FACE_WIDTH), FACE_SCORE)


def face_features(frames: list[np.ndarray]) -> dict:
    detector = _face_detector()
    with_face, areas = 0, []
    for frame in frames:
        h, w = frame.shape[:2]
        img = cv2.resize(frame, (FACE_WIDTH, max(1, round(h * FACE_WIDTH / w))))
        detector.setInputSize((img.shape[1], img.shape[0]))
        _, faces = detector.detect(img)
        if faces is not None and len(faces):
            with_face += 1
            areas.append(float((faces[:, 2] * faces[:, 3]).max()) / (img.shape[0] * img.shape[1]))
        else:
            areas.append(0.0)
    return {"face_frame_ratio": with_face / len(frames), "face_area_ratio": float(np.mean(areas))}


def extract(item: dict) -> dict:
    cv2.setNumThreads(1)
    path = video_file(item["video_path"])
    times, scores, bright, sat, contrast = [], [], [], [], []
    motion: list[tuple[float, float, float]] = []  # (t_prev, t_cur, mean abs gray diff)
    prev_hsv = ref_gray = None
    ref_t = 0.0

    with av.open(str(path)) as container:
        origin = (container.start_time or 0) / av.time_base
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 2
        height = max(2, round(stream.height * SMALL_WIDTH / stream.width))
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin
            img = frame.to_ndarray(format="bgr24", width=SMALL_WIDTH, height=height)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            scores.append(0.0 if prev_hsv is None else float(cv2.absdiff(hsv, prev_hsv).mean()))
            times.append(t)
            bright.append(float(hsv[..., 2].mean()))
            sat.append(float(hsv[..., 1].mean()))
            contrast.append(float(gray.std()))
            if ref_gray is None:
                ref_gray, ref_t = gray, t
            elif t - ref_t >= MOTION_STEP_S - 1e-3:  # fixed time step: comparable at 30 and 60 fps
                motion.append((ref_t, t, float(cv2.absdiff(gray, ref_gray).mean())))
                ref_gray, ref_t = gray, t
            prev_hsv = hsv
    if len(times) < 2:
        raise RuntimeError("fewer than 2 decodable frames")

    t_arr, s_arr = np.array(times), np.array(scores, np.float32)
    cuts = detect_cuts(t_arr, s_arr)
    duration = float(t_arr[-1] + np.median(np.diff(t_arr)))
    shots = np.diff(np.r_[0.0, cuts, duration])
    within = [d / (b - a) for a, b, d in motion if not np.any((cuts > a) & (cuts <= b))]

    out_dir = INTERIM / "visual"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{item['pid']}.npz", times=t_arr, scores=s_arr,
                        cuts=cuts, duration=duration)
    return {
        "duration_s": duration, "fps": float(1 / np.median(np.diff(t_arr))),
        "n_cuts": len(cuts), "cut_rate": len(cuts) / duration,
        "shot_len_median": float(np.median(shots)),
        "motion_within_shot": float(np.mean(within)) if within else np.nan,
        "brightness_mean": float(np.mean(bright)), "brightness_std": float(np.std(bright)),
        "saturation_mean": float(np.mean(sat)), "contrast_mean": float(np.mean(contrast)),
        **face_features(sample_frames(path, N_FRAMES)),
    }
