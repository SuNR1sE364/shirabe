import subprocess


def decode(path, rate=24000, *, check_only=False):
    """Decode from the beginning, keeping sample zero at audio time zero."""
    target = ["-f", "null", "-"] if check_only else ["-f", "f32le", "-"]
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:a:0", "-ac", "1", "-ar", str(rate), *target],
        capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"{path}: {result.stderr.decode(errors='replace')}")
    if not check_only:
        import numpy as np
        return np.frombuffer(result.stdout, dtype="<f4")
