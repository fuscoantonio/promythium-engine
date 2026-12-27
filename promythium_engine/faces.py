"""Face geometry and tracking shared by detection and embedding.

Alignment is required, not a refinement: recognition models are trained on
faces warped to a fixed template, and raw boxes embed far worse.
"""
import cv2
import numpy as np

# The canonical ArcFace 5-point template at 112x112. Every model trained in that
# lineage expects eyes, nose and mouth corners at these coordinates.
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

CROP_SIZE = 112


def align(image, landmarks):
    """Warp a face onto the template. None when the transform is degenerate."""
    pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if len(pts) != len(TEMPLATE):
        return None
    m, _ = cv2.estimateAffinePartial2D(pts, TEMPLATE, method=cv2.LMEDS)
    if m is None:
        return None
    return cv2.warpAffine(image, m, (CROP_SIZE, CROP_SIZE), borderValue=0)


def quality(landmarks, box):
    """Rough usability score for a detected face: bigger and more frontal wins.

    Frontality: on a face turned away, the nose sits off-centre between the
    eyes, and the ratio degrades smoothly with yaw.
    """
    pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    height = max(1.0, float(box[3] - box[1]))
    if len(pts) < 3:
        return height
    left_eye, right_eye, nose = pts[0], pts[1], pts[2]
    eye_span = float(np.linalg.norm(right_eye - left_eye)) + 1e-6
    midpoint = (left_eye + right_eye) / 2.0
    offset = abs(float(nose[0] - midpoint[0])) / eye_span
    return height * max(0.0, 1.0 - 2.0 * offset)


def preprocess(crops):
    """Aligned BGR crops -> NCHW float32 in [-1, 1], the range these models
    were trained on."""
    x = np.stack(crops)[:, :, :, ::-1].astype(np.float32)
    x = (x / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def body_from_face(x1, y1, x2, y2, w, h):
    """Approximate torso from a face box. Good enough for seated, consistently
    framed subjects only."""
    fw, fh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    return (max(0, int(cx - fw * 1.5)), max(0, int(y1)),
            min(w, int(cx + fw * 1.5)), min(h, int(y2 + fh * 4)))


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if not inter:
        return 0.0
    ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ar if ar else 0.0


class Tracker:
    """Association by geometry AND appearance.

    IoU alone is wrong at low sampling rates: at 1fps consecutive samples are
    often different shots, and a cut between two centred talking heads overlaps
    perfectly. So a match must also look like the same face.

    The appearance threshold is deliberately permissive: rejecting a true match
    only splits a track, which clustering reassembles; accepting a false one
    fuses two people for good.
    """

    def __init__(self, iou_min=0.3, max_gap_s=1.5, keep_crops=4,
                 appearance_min=0.35):
        self.iou_min, self.max_gap_s = iou_min, max_gap_s
        self.keep_crops = keep_crops
        self.appearance_min = appearance_min
        self.open, self.closed = [], []

    def update(self, t, dets, frame=None, crops=None):
        """`crops`, when given, are the detections' aligned crops, one per det
        or None; otherwise they are aligned from `frame`."""
        for tr in self.open:
            tr["matched"] = False
        for di, (box, lms, score, vec) in enumerate(dets):
            best, best_iou = None, self.iou_min
            for tr in self.open:
                if tr["matched"] or t - tr["end"] > self.max_gap_s:
                    continue
                v = _iou(box, tr["boxes"][-1])
                if v <= best_iou:
                    continue
                if vec is not None and tr.get("appearance") is not None:
                    if float(np.dot(vec, tr["appearance"])) < self.appearance_min:
                        continue
                best, best_iou = tr, v
            if best is None:
                best = {"start": t, "boxes": [], "times": [], "scores": [],
                        "crops": [], "appearance": None, "seen": 0}
                self.open.append(best)
            best.update(matched=True, end=t)
            best["boxes"].append(box)
            best["times"].append(t)
            best["scores"].append(float(score))
            # running mean, not the last frame, so one odd frame cannot drag
            # the reference onto a different person
            if vec is not None:
                n = best["seen"]
                acc = vec if best["appearance"] is None else (
                    (best["appearance"] * n + vec) / (n + 1))
                best["appearance"] = acc / (np.linalg.norm(acc) + 1e-9)
                best["seen"] = n + 1
            # Keep the BEST crops, not the first: a track opens as someone turns
            # into frame, so the earliest frames are the blurred profiles.
            a = crops[di] if crops is not None else (
                align(frame, lms) if frame is not None else None)
            if a is not None:
                q = quality(lms, box)
                kept = best["crops"]
                if len(kept) < self.keep_crops:
                    kept.append((q, round(t, 2), a))
                else:
                    worst = min(range(len(kept)), key=lambda i: kept[i][0])
                    if q > kept[worst][0]:
                        kept[worst] = (q, round(t, 2), a)
        still = []
        for tr in self.open:
            (still if t - tr["end"] <= self.max_gap_s else self.closed).append(tr)
        self.open = still

    def finish(self):
        self.closed.extend(self.open)
        self.open = []
        return self.closed
