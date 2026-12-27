"""Face tracking and face embedding.

One track is one continuous on-screen face, linked by IoU and appearance
(faces.Tracker). Embedding runs on landmark-aligned crops, which is mandatory:
raw crops of one person barely resemble each other.
"""
import time

import numpy as np

from .. import media
from ..config import FaceEmbeddingConfig, FaceTrackingConfig, MediaConfig
from ..faces import Tracker, align, body_from_face, preprocess, quality
from ..types import FaceTrack, FaceTracking, FaceVectors, TrackCrop


def _gpu_id(device: str | None) -> int:
    """batch_face wants an index, not a torch device string."""
    if device is None:
        import torch
        return 0 if torch.cuda.is_available() else -1
    if device == "cpu":
        return -1
    _, _, idx = device.partition(":")
    return int(idx) if idx else 0


class ArcFaceEmbedder:
    def __init__(self, config: FaceEmbeddingConfig | None = None):
        self.config = config or FaceEmbeddingConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            import timm
            import torch
            m = timm.create_model(self.config.model, pretrained=True,
                                  num_classes=0).eval()
            if self.config.device:
                m = m.to(self.config.device)
            elif torch.cuda.is_available():
                m = m.cuda()
            self._model = m
        return self._model

    def embed_raw(self, crops: list[np.ndarray]) -> np.ndarray:
        """One torch call for the whole list: the tracker sends a frame batch's
        crops up together."""
        import torch
        model = self._load()
        with torch.inference_mode():
            x = torch.from_numpy(preprocess(crops))
            x = x.to(next(model.parameters()).device)
            e = torch.nn.functional.normalize(model(x), dim=1)
            return e.float().cpu().numpy()

    def embed_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        import torch
        model = self._load()
        batch = self.config.batch
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch):
                x = torch.from_numpy(preprocess(crops[i:i + batch]))
                x = x.to(next(model.parameters()).device)
                e = torch.nn.functional.normalize(model(x), dim=1)
                out.append(e.float().cpu().numpy())
        return np.concatenate(out)

    def embed_tracks(self, track_crops: list[list[np.ndarray]]) -> FaceVectors:
        """One vector per track, plus a local people grouping.

        Averaging a track's crops is deliberate: they differ by pose and blur,
        not identity. Do not do the same for clusters, where averaging
        thousands of members collapses toward the middle of embedding space.
        """
        t0 = time.time()
        flat = [crop for crops in track_crops for crop in crops]
        vectors = self.embed_crops(flat)
        i, per_track = 0, []
        for crops in track_crops:
            v = vectors[i:i + len(crops)].mean(axis=0)
            i += len(crops)
            per_track.append(v / (np.linalg.norm(v) + 1e-9))
        stacked = np.stack(per_track)
        labels = _group(stacked, self.config.group_distance)
        return FaceVectors(vectors=stacked, labels=tuple(labels),
                           model=self.config.model,
                           elapsed_s=time.time() - t0)


class RetinaFaceTracker:
    def __init__(self, config: FaceTrackingConfig | None = None,
                 media_config: MediaConfig | None = None,
                 embedder: ArcFaceEmbedder | None = None):
        self.config = config or FaceTrackingConfig()
        self.media = media_config or MediaConfig()
        self.embedder = embedder or ArcFaceEmbedder()
        self._detector = None

    def _load(self):
        """Not InsightFace: onnxruntime-gpu wheels carry no sm_120 kernels and
        fall back to CPU silently while still returning correct results."""
        if self._detector is None:
            from batch_face import RetinaFace
            self._detector = RetinaFace(gpu_id=_gpu_id(self.config.device),
                                        network=self.config.network)
        return self._detector

    def _appearance(self, frames, per_frame):
        """(vectors, aligned crops) for every detection in a frame batch,
        both lists per frame, entries aligned with that frame's detections
        and None where alignment failed. The crops are returned so the tracker
        does not align them a second time.
        """
        crops, where = [], []
        for fi, (frame, dets) in enumerate(zip(frames, per_frame)):
            for di, (box, lms, score) in enumerate(dets):
                a = align(frame, lms)
                if a is not None:
                    crops.append(a)
                    where.append((fi, di))
        vecs_out = [[None] * len(d) for d in per_frame]
        crops_out = [[None] * len(d) for d in per_frame]
        if not crops:
            return vecs_out, crops_out
        vectors = self.embedder.embed_raw(crops)
        for (fi, di), v, crop in zip(where, vectors, crops):
            vecs_out[fi][di] = v
            crops_out[fi][di] = crop
        return vecs_out, crops_out

    def track(self, path: str) -> FaceTracking:
        c = self.config
        detector = self._load()
        tracker = Tracker(c.iou_min, c.max_gap_s, c.keep_crops,
                          c.appearance_min)
        frame_w = frame_h = 0
        seen = 0

        t0 = time.time()
        for times, frames in media.iter_frames(
                path, fps=c.sample_fps, max_height=c.max_height,
                batch=c.batch, skip_frame=c.skip_frame or None,
                ffmpeg=self.media.ffmpeg, ffprobe=self.media.ffprobe):
            frame_h, frame_w = frames[0].shape[:2]
            per_frame = list(detector(frames, threshold=c.threshold))
            vecs, crops = self._appearance(frames, per_frame)
            for t, dets, dvecs, dcrops in zip(times, per_frame, vecs, crops):
                tracker.update(
                    t, [(b, l, s, v) for (b, l, s), v in zip(dets, dvecs)],
                    crops=dcrops)
            seen += len(frames)

        tracks = []
        for tr in tracker.finish():
            if len(tr["boxes"]) < c.min_frames:
                continue
            boxes = np.array(tr["boxes"], dtype=float)
            med = boxes.mean(axis=0)
            x1, y1, x2, y2 = [int(v) for v in med]
            crops = tuple(
                TrackCrop(quality=q, time=t, image=crop)
                for q, t, crop in sorted(tr["crops"], key=lambda r: -r[0])
                if q >= c.min_crop_quality)
            tracks.append(FaceTrack(
                start=tr["start"], end=tr["end"],
                face_box=(x1, y1, x2, y2),
                body_box=body_from_face(x1, y1, x2, y2, frame_w, frame_h),
                trajectory=tuple(
                    (round(t, 2), *[int(v) for v in b])
                    for t, b in zip(tr["times"], tr["boxes"])),
                score_median=round(float(np.median(tr["scores"])), 4),
                frames=len(tr["boxes"]),
                crops=crops))
        return FaceTracking(tracks=tuple(tracks), frame_width=frame_w,
                            frame_height=frame_h, frames_seen=seen,
                            sample_fps=c.sample_fps, model=c.network,
                            elapsed_s=time.time() - t0)


def _group(X, distance):
    """Tracks -> people, within one content, so the global pass clusters a
    handful of local identities rather than every track.

    Complete linkage: over-splitting is recoverable later, over-merging is not.
    """
    if len(X) < 2:
        return [0] * len(X)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    Z = linkage(pdist(X, metric="cosine"), method="complete")
    return [int(v) for v in fcluster(Z, t=distance, criterion="distance")]
