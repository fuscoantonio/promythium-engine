"""Requirements checks for the engine image.

Run: python tests/test_requirements.py (from the repo root).
"""
import pathlib
import sys

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got}\n       want {want}")


def close(name, got, want, tol=1e-6):
    global PASS, FAIL
    if abs(got - want) <= tol:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}: got {got}, want {want} (+-{tol})")



# faster-whisper takes any `av`, and PyAV 19 dropped the `metadata_errors` its
# decode_audio passes. The build never reads lock.txt, so the pin has to live
# in a file engine.txt pulls in, and agree with the lock.
def _reqs(name, seen=None):
    seen = seen if seen is not None else set()
    out = {}
    path = pathlib.Path(__file__).resolve().parents[1] / "requirements" / name
    if name in seen:
        return out
    seen.add(name)
    for ln in path.read_text().splitlines():
        ln = ln.split("#")[0].strip()
        if ln.startswith("-r "):
            out.update(_reqs(ln[3:].strip(), seen))
        elif "==" in ln:
            k, v = ln.split("==", 1)
            out[k.strip().lower()] = v.strip()
    return out


_engine_pins = _reqs("engine.txt")
_lock_pins = _reqs("lock.txt")
check("engine image: av is pinned where the build installs it, to the version lock.txt records",
      (_engine_pins.get("av"), _engine_pins.get("av") == _lock_pins.get("av")), ("18.0.0", True))

# doctr pulls pypdfium2 in on its own; the pages and text capabilities must run
# on the same version, so the image pins what the lock records.
check("engine image: pypdfium2 is pinned where the build installs it, to the version lock.txt records",
      (_engine_pins.get("pypdfium2"), _engine_pins.get("pypdfium2") == _lock_pins.get("pypdfium2")),
      ("5.12.1", True))


print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
