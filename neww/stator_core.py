# -*- coding: utf-8 -*-
"""
He thong nhan dien tam va goc xoay stator motor bang OpenCV.
Phuong phap goc: Radial Signature Matching + Least Squares.
"""

from __future__ import print_function

import math

import cv2
import numpy as np


CONFIG = {
    "expected_count": 12,
    "crop": {"x": 0, "y": 0, "w": 0, "h": 0},
    "clahe": {"use": True, "clipLimit": 2.5, "tileGridSize": (8, 8)},
    "hough": {
        "dp": 1.2,
        "param1": 110,
        "param2": 38,
        "minRadius": 32,
        "maxRadius": 120,
        "minDist": 120,
        "min_center_dist": 90,
        "edge_score_threshold": 0.18,
        "radius_consensus_tol": 6,
    },
    "binary": {
        "use_canny": True,
        "canny_low": 70,
        "canny_high": 170,
        "threshold": 0,
        "open_kernel": 3,
        "close_kernel": 5,
        "open_iter": 1,
        "close_iter": 1,
        "min_contour_area": 200,
    },
    "signature": {
        "smooth_kernel": 9,
        "invalid_fill": "nearest",  # nearest | zero
    },
    "angle": {
        "reliability_mse_threshold": 0.45,
    },
}


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    if CONFIG["clahe"]["use"]:
        clahe = cv2.createCLAHE(
            clipLimit=CONFIG["clahe"]["clipLimit"], tileGridSize=CONFIG["clahe"]["tileGridSize"]
        )
        gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def crop_work_roi(image):
    h, w = image.shape[:2]
    x = max(0, int(CONFIG["crop"]["x"]))
    y = max(0, int(CONFIG["crop"]["y"]))
    cw = int(CONFIG["crop"]["w"]) if int(CONFIG["crop"]["w"]) > 0 else (w - x)
    ch = int(CONFIG["crop"]["h"]) if int(CONFIG["crop"]["h"]) > 0 else (h - y)
    x2 = min(w, x + cw)
    y2 = min(h, y + ch)
    if x >= x2 or y >= y2:
        return image.copy(), (0, 0)
    return image[y:y2, x:x2].copy(), (x, y)


def circle_edge_score(edges, cx, cy, r):
    if r < 8:
        return 0.0
    h, w = edges.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = (dist >= r - 3) & (dist <= r + 3)
    total = int(ring.sum())
    if total == 0:
        return 0.0
    return float((edges[ring] > 0).sum()) / float(total)


def radius_consensus_filter(candidates, tol):
    if not candidates:
        return []
    bins = {}
    for c in candidates:
        r = int(c[2])
        k = int(round(float(r) / float(max(1, tol))))
        bins[k] = bins.get(k, 0) + 1
    dom = max(bins.items(), key=lambda kv: kv[1])[0] * max(1, tol)
    return [c for c in candidates if abs(c[2] - dom) <= tol]


def dedup_circles(candidates, min_dist):
    kept = []
    for cx, cy, r, score in sorted(candidates, key=lambda x: x[3], reverse=True):
        ok = True
        for kx, ky, _, _ in kept:
            if math.hypot(cx - kx, cy - ky) < min_dist:
                ok = False
                break
        if ok:
            kept.append((cx, cy, r, score))
    return kept


def detect_stator_center(roi_bgr):
    gray = preprocess_image(roi_bgr)
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 70, 170)

    hcfg = CONFIG["hough"]
    min_r = int(hcfg["minRadius"])
    max_r = int(hcfg["maxRadius"])
    min_dist = int(hcfg["minDist"])

    def _collect_candidates(cur_min_r, cur_max_r, cur_min_dist, p2_values, edge_threshold, use_edge_gate=True):
        out = []
        for p2 in p2_values:
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=float(hcfg["dp"]),
                minDist=float(cur_min_dist),
                param1=float(hcfg["param1"]),
                param2=float(p2),
                minRadius=int(cur_min_r),
                maxRadius=int(cur_max_r),
            )
            if circles is None:
                continue
            for cx, cy, r in np.round(circles[0]).astype(int):
                if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
                    continue
                if not (cur_min_r <= r <= cur_max_r):
                    continue
                score = circle_edge_score(edges, cx, cy, r)
                if use_edge_gate and score < float(edge_threshold):
                    continue
                out.append((int(cx), int(cy), int(r), float(score)))
        return out

    p2_list = [int(hcfg["param2"]), int(hcfg["param2"] + 6), max(18, int(hcfg["param2"] - 6))]
    candidates = _collect_candidates(min_r, max_r, min_dist, p2_list, hcfg["edge_score_threshold"], use_edge_gate=True)

    # Fallback cho anh 1 stator/can canh: no'i gate edge va mo rong maxRadius.
    if not candidates:
        relaxed_edge = max(0.03, float(hcfg["edge_score_threshold"]) * 0.35)
        max_r2 = max(max_r, int(min(h, w) * 0.48))
        min_dist2 = max(40, int(min_dist * 0.6))
        p2_list2 = [max(14, int(hcfg["param2"] - 12)), max(18, int(hcfg["param2"] - 6)), int(hcfg["param2"])]
        candidates = _collect_candidates(min_r, max_r2, min_dist2, p2_list2, relaxed_edge, use_edge_gate=True)

    # Neu van rong, giu candidate theo diem edge cao nhat thay vi loai het.
    if not candidates:
        max_r3 = max(max_r, int(min(h, w) * 0.48))
        min_dist3 = max(35, int(min_dist * 0.5))
        p2_list3 = [max(12, int(hcfg["param2"] - 14)), max(16, int(hcfg["param2"] - 8))]
        candidates = _collect_candidates(min_r, max_r3, min_dist3, p2_list3, 0.0, use_edge_gate=False)

    expected = int(CONFIG["expected_count"])
    candidates = dedup_circles(candidates, max(int(hcfg["min_center_dist"]), int(min_dist * 0.7)))

    if expected <= 2:
        # Anh it stator/can canh: uu tien vong lon de tranh nham canh/rang nho.
        candidates = sorted(candidates, key=lambda x: (x[2], x[3]), reverse=True)
    else:
        candidates = radius_consensus_filter(candidates, int(hcfg["radius_consensus_tol"]))
        candidates = sorted(candidates, key=lambda x: (x[3], x[2]), reverse=True)

    if expected > 0:
        candidates = candidates[:expected]

    candidates = sorted(candidates, key=lambda x: (x[1], x[0]))
    return [(c[0], c[1], c[2]) for c in candidates]


def crop_stator(roi_bgr, cx, cy, r):
    h, w = roi_bgr.shape[:2]
    half = int(max(1, round(float(r) * 2.4)))
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, cx + half)
    y2 = min(h, cy + half)
    return roi_bgr[y1:y2, x1:x2].copy(), x1, y1


def extract_outer_contour(stator_crop):
    # Theo pipeline: gray -> Gaussian Blur -> Canny/threshold -> morphology close -> contours.
    gray = cv2.cvtColor(stator_crop, cv2.COLOR_BGR2GRAY) if len(stator_crop.shape) == 3 else stator_crop.copy()
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    bcfg = CONFIG["binary"]

    if bcfg["use_canny"]:
        bw = cv2.Canny(gray, int(bcfg["canny_low"]), int(bcfg["canny_high"]))
    else:
        th = int(bcfg["threshold"])
        if th <= 0:
            _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, bw = cv2.threshold(gray, th, 255, cv2.THRESH_BINARY)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(bcfg["close_kernel"]), int(bcfg["close_kernel"])))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close, iterations=int(bcfg["close_iter"]))

    cnt_info = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = cnt_info[0] if len(cnt_info) == 2 else cnt_info[1]
    if not contours:
        return None, bw

    contours = [c for c in contours if cv2.contourArea(c) >= float(bcfg["min_contour_area"])]
    if not contours:
        return None, bw

    contour = max(contours, key=cv2.contourArea)
    return contour, bw


def _fill_invalid_signature(R):
    valid_idx = np.where(R > 0)[0]
    if valid_idx.size == 0:
        return R

    if CONFIG["signature"]["invalid_fill"] == "zero":
        return R

    for i in range(360):
        if R[i] > 0:
            continue
        d = np.abs(valid_idx - i)
        d = np.minimum(d, 360 - d)
        nearest = valid_idx[int(np.argmin(d))]
        R[i] = R[nearest]
    return R


def _smooth_circular_profile(R, ksize):
    ksize = int(max(1, ksize))
    if ksize % 2 == 0:
        ksize += 1
    if ksize <= 1:
        return R

    pad = ksize // 2
    ext = np.concatenate([R[-pad:], R, R[:pad]])
    kernel = np.ones(ksize, dtype=np.float32) / float(ksize)
    sm = np.convolve(ext, kernel, mode="same")
    return sm[pad : pad + 360]


def build_radial_signature(contour, center_xy):
    cx, cy = float(center_xy[0]), float(center_xy[1])
    R = np.zeros(360, dtype=np.float32)

    pts = contour.reshape(-1, 2)
    for p in pts:
        x, y = float(p[0]), float(p[1])
        dx, dy = x - cx, y - cy
        r = math.hypot(dx, dy)
        theta = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
        idx = int(round(theta)) % 360
        if r > R[idx]:
            R[idx] = r

    R = _fill_invalid_signature(R)
    R = _smooth_circular_profile(R, CONFIG["signature"]["smooth_kernel"])
    return R


def normalize_profile(R):
    R = np.asarray(R, dtype=np.float32)
    mu = float(np.mean(R))
    sd = float(np.std(R))
    if sd < 1e-6:
        return R - mu
    return (R - mu) / sd


def find_angle_by_least_squares(R_cur, R_ref):
    cur = normalize_profile(R_cur)
    ref = normalize_profile(R_ref)

    best_angle = 0
    best_err = float("inf")
    errors = np.zeros(360, dtype=np.float64)

    for a in range(360):
        # E(a) = sum [R_cur(theta) - R_ref(theta - a)]^2
        shifted = np.roll(ref, -a)
        e = np.mean((cur - shifted) ** 2)
        errors[a] = e
        if e < best_err:
            best_err = float(e)
            best_angle = int(a)

    return best_angle, best_err, errors


def draw_result(image, results):
    out = image.copy()
    for item in results:
        cx = int(item["center_px"][0])
        cy = int(item["center_px"][1])
        r = int(item["radius_px"])
        angle = item["rotation_angle_deg"]

        color = (0, 255, 0) if item.get("is_reliable", True) else (0, 0, 255)
        cv2.circle(out, (cx, cy), r, color, 2)
        cv2.drawMarker(out, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)

        if angle is not None:
            rad = math.radians(float(angle))
            ln = int(max(20, r * 0.9))
            ex = int(cx + ln * math.cos(rad))
            ey = int(cy + ln * math.sin(rad))
            cv2.arrowedLine(out, (cx, cy), (ex, ey), (255, 255, 0), 2, tipLength=0.25)

        cv2.putText(out, "ID{}".format(item["stator_id"]), (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        txt = "{:.1f} deg".format(angle) if angle is not None else "N/A"
        cv2.putText(out, txt, (cx + 8, cy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)
        cv2.putText(out, "mse:{:.3f}".format(float(item.get("least_squares_error", 0.0))), (cx + 8, cy + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)
        if not item.get("is_reliable", True):
            cv2.putText(out, "LOW CONF", (cx + 8, cy + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    return out


def _build_reference_signature(template_img):
    contour_ref, _ = extract_outer_contour(template_img)
    if contour_ref is None:
        return None

    h, w = template_img.shape[:2]
    center_ref = (w / 2.0, h / 2.0)
    return build_radial_signature(contour_ref, center_ref)


def process_single_image(image_path, template_path):
    image = read_image(image_path)
    template = read_image(template_path)
    if image is None or template is None:
        return None, []

    R_ref = _build_reference_signature(template)

    roi, (ox, oy) = crop_work_roi(image)
    circles = detect_stator_center(roi)

    results = []
    for idx, (cx, cy, r) in enumerate(circles, start=1):
        crop, x1, y1 = crop_stator(roi, cx, cy, r)
        contour_cur, _ = extract_outer_contour(crop)

        angle = None
        min_err = float("inf")
        reliable = False

        if contour_cur is not None and R_ref is not None:
            local_center = (float(cx - x1), float(cy - y1))
            R_cur = build_radial_signature(contour_cur, local_center)
            angle, min_err, _ = find_angle_by_least_squares(R_cur, R_ref)
            reliable = bool(min_err <= float(CONFIG["angle"]["reliability_mse_threshold"]))

        gx, gy = cx + ox, cy + oy
        results.append(
            {
                "stator_id": idx,
                "center_px": (int(gx), int(gy)),
                "radius_px": int(r),
                "rotation_angle_deg": None if angle is None else float(angle),
                "least_squares_error": float(min_err),
                "score": float(min_err),  # backward-compatible key for old UI
                "is_reliable": reliable,
                "warning": None if reliable else ("Template khong hop le" if R_ref is None else "Goc xoay khong dang tin cay (mse cao)"),
                "X_robot": None,
                "Y_robot": None,
                "theta_robot": None,
            }
        )

    annotated = draw_result(image, results)
    return annotated, results


# Backward-compatible aliases
read_image_unicode = read_image
detect_circles = detect_stator_center
draw_results = draw_result
