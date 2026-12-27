"""ffmpeg helpers so every capability decodes media identically.

The binaries are kwargs rather than module state so two engines in one process
can use two builds.
"""
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def decoded_bytes(duration_s, sr, itemsize=4):
    return int((duration_s or 0) * sr * itemsize)


def load_f32(path, sr, start=None, dur=None, max_bytes=None,
             ffmpeg=FFMPEG, ffprobe=FFPROBE):
    """Decode any audio/video file to mono float32 at `sr`.

    Streams the pipe into one bytearray: peak ~1x the array (capture_output
    peaks at 2x), and frombuffer over a mutable buffer stays writable for
    torch. `max_bytes` refuses an oversized decode rather than chunking it,
    because diarization labels would not correspond across chunks.
    """
    if max_bytes:
        need = decoded_bytes(
            dur if dur is not None else probe_duration(path, ffprobe=ffprobe), sr)
        if need > max_bytes:
            raise MemoryError(
                f"{path}: decoding needs ~{need/1e9:.1f} GB at {sr} Hz, over "
                f"the {max_bytes/1e9:.1f} GB cap. Raise "
                f"media.max_decode_bytes, or split this content.")
    cmd = [ffmpeg, "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, bufsize=0)
    # stderr drains on its own thread, or a full stderr pipe deadlocks a
    # reader blocked on stdout
    errbuf = []
    drain = threading.Thread(target=lambda: errbuf.append(proc.stderr.read()),
                             daemon=True)
    drain.start()
    buf = bytearray()
    chunk = bytearray(1 << 20)
    view = memoryview(chunk)
    try:
        while True:
            n = proc.stdout.readinto(chunk)
            if not n:
                break
            buf += view[:n]
    finally:
        proc.stdout.close()
        drain.join(timeout=10)
        proc.stderr.close()
        returncode = proc.wait()
    if returncode:
        raise subprocess.CalledProcessError(
            returncode, cmd, stderr=errbuf[0] if errbuf else b"")
    return np.frombuffer(buf, dtype=np.float32)


def probe_duration(path, ffprobe=FFPROBE):
    """Duration in seconds, or None if unreadable."""
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception:
        return None


# Stream copy keeps the bytes identical, so the container must be one the codec
# is legal in (an .m4a cannot hold opus).
_AUDIO_CONTAINER = {"aac": ".m4a", "mp3": ".mp3", "opus": ".opus",
                    "vorbis": ".ogg", "flac": ".flac"}


def audio_codec(path, ffprobe=FFPROBE):
    try:
        return subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip() or None
    except Exception:
        return None


# Every speech model here resamples to 16 kHz mono on load.
WORKING_SR = 16000


def audio_path_for(src, mode="copy", ffprobe=FFPROBE):
    if mode == "flac16":
        return Path(src).with_suffix(".flac")
    return Path(src).with_suffix(
        _AUDIO_CONTAINER.get(audio_codec(src, ffprobe=ffprobe), ".mka"))


def extract_audio(src, dst, mode="copy", ffmpeg=FFMPEG):
    """Pull the audio track out of a media file.

    `copy` stream-copies it, bit-identical. `flac16` writes 16 kHz mono FLAC:
    lossless at the rate the models use and much faster to read, but the
    original rate is gone.
    """
    if mode == "flac16":
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(src), "-vn",
             "-ac", "1", "-ar", str(WORKING_SR), "-c:a", "flac",
             # 16-bit explicitly: ffmpeg defaults FLAC to 24-bit here
             "-sample_fmt", "s16", "-compression_level", "5", str(dst)],
            check=True)
    else:
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(src), "-vn", "-c:a", "copy",
             str(dst)],
            check=True)
    return Path(dst)


def decode_cmd(path, fps, w, h, skip_frame=None, ffmpeg=FFMPEG):
    """The ffmpeg argv for sampled raw-frame decoding.

    `-skip_frame` is a DECODER option and must precede `-i`: after it, ffmpeg
    silently ignores it and decodes every frame.
    """
    cmd = [ffmpeg, "-v", "error"]
    if skip_frame:
        cmd += ["-skip_frame", str(skip_frame)]
    return cmd + ["-i", str(path), "-vf", f"fps={fps},scale={w}:{h}",
                  "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


def iter_frames(path, fps=1.0, max_height=1080, batch=32, skip_frame=None,
                ffmpeg=FFMPEG, ffprobe=FFPROBE):
    """Yield (timestamps, frames) batches of BGR uint8 arrays, decoded at `fps`.

    `fps` does NOT reduce decode cost: the filter drops frames after they are
    decoded. `skip_frame` is what decodes fewer.
    """
    w, h = _probe_size(path, ffprobe=ffprobe)
    if not w:
        return
    if max_height and h > max_height:
        w, h = int(w * max_height / h) // 2 * 2, max_height
    cmd = decode_cmd(path, fps, w, h, skip_frame, ffmpeg=ffmpeg)
    size = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size * batch)

    # A reader thread keeps ffmpeg decoding while the consumer works; without
    # it ffmpeg blocks on a full pipe during every GPU batch. Bounded to two
    # batches of readahead.
    ahead: "queue.Queue" = queue.Queue(maxsize=2)

    def _read():
        idx, ts, frames = 0, [], []
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
                ts.append(idx / fps)
                idx += 1
                if len(frames) == batch:
                    ahead.put((ts, frames))
                    ts, frames = [], []
            if frames:
                ahead.put((ts, frames))
        except ValueError:
            pass                    # stdout closed under us: consumer left
        finally:
            ahead.put(None)

    reader = threading.Thread(target=_read, daemon=True,
                              name="decode-ahead")
    reader.start()
    try:
        while True:
            item = ahead.get()
            if item is None:
                break
            yield item
    finally:
        # Order matters: kill unblocks a reader mid-read, draining unblocks a
        # reader on put(), then reap.
        proc.kill()
        while reader.is_alive():
            try:
                ahead.get(timeout=0.05)
            except queue.Empty:
                pass
        proc.stdout.close()
        proc.wait()


def _probe_size(path, ffprobe=FFPROBE):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        w, h = out.split("x")[:2]
        return int(w), int(h)
    except Exception:
        return None, None


def has_video(path, ffprobe=FFPROBE):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        return out.startswith("video")
    except Exception:
        return False


def extract_keyframes(path, dest_dir, interval_s=5.0, max_height=1080, quality=3,
                      ffmpeg=FFMPEG):
    """Sample one frame every `interval_s` as NNNNNN.jpg; frame N is at time
    N * interval_s, so the filename is the timestamp."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    vf = f"fps=1/{interval_s}"
    if max_height:
        vf += f",scale=-2:'min({max_height},ih)'"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(path),
         "-vf", vf, "-q:v", str(quality), "-fps_mode", "vfr",
         str(dest_dir / "%06d.jpg")],
        check=True)
    return sorted(dest_dir.glob("*.jpg"))


def verify_media(path, expected_s, tolerance=0.98, tail_s=2.0, sr=16000,
                 ffmpeg=FFMPEG, ffprobe=FFPROBE):
    """True if the file really holds the audio the source claimed.

    The header is not evidence: m4a keeps duration at the front, so a truncated
    file still reports full length. Hence a window is decoded near the END, the
    only part truncation removes. No expected duration: any readable file passes.
    """
    got = probe_duration(str(path), ffprobe=ffprobe)
    if got is None:
        return False
    if not expected_s:
        return True
    if got < expected_s * tolerance:
        return False

    start = max(0.0, min(got, expected_s) - tail_s)
    try:
        tail = load_f32(str(path), sr, start=start, dur=tail_s,
                        ffmpeg=ffmpeg, ffprobe=ffprobe)
    except Exception:
        return False
    return len(tail) >= 0.5 * tail_s * sr
