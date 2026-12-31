"""Local single-user file bridge for the Arcade Alpha Lua tool."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import math
import os
import re
from pathlib import Path
import sys
import time
import traceback
import uuid

import soundfile as sf

from shirabe import CHECKPOINT_DIR
from shirabe.aff_parser import parse_aff_text
from shirabe.arcade.region import event_rows, region, retained, select_result


def atomic(path: Path, data: str):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf-8", newline="\n")
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def resolve_audio(path: str, key: str) -> Path:
    if not path:
        log = Path.home() / "AppData/LocalLow/NCat/Arcade-Alpha/Player.log"
        matches = re.findall(r'\[AdeProjectManager::LoadMusicAsync\] path="([^"]+)"',
                             log.read_text(encoding="utf-8", errors="replace"))
        if not matches:
            raise ValueError(f"无法定位工程音频，请重新打开工程。日志: {log}")
        path = matches[-1]
    audio = Path(path)
    if not audio.is_absolute() or not audio.is_file():
        raise ValueError(f"音频路径无效: {audio}")
    marker = audio.parent / "Arcade/Shirabe.session"
    if marker.read_text(encoding="utf-8-sig") != key:
        raise ValueError("加载的音频与当前工程不符，请重新打开工程")
    return audio


def run_job(request: str, folder: Path, weights: Path) -> str:
    from shirabe.cli.generate import generate

    path, options, text = request.split("\n", 2)
    audio = resolve_audio(path, folder.name)
    start, bars, constant, seed = options.split()
    if not 1 <= float(constant) <= 12 or not 0 <= int(seed) <= 2147483647:
        raise ValueError("定数应为 1–12，种子应为非负整数")
    chart = parse_aff_text(text)
    duration = sf.info(audio).duration * 1000
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("无法读取音频长度")
    span = region(chart, int(start), int(bars), duration)
    outside = retained(chart, span)
    timing = folder / "input.aff"
    timing.write_text(text, encoding="utf-8")
    original = audio.stat()
    with audio.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    cache = folder.parent / "cache" / f"{digest}.npz"
    cache.parent.mkdir(exist_ok=True)
    args = [str(audio), "--timing-aff", str(timing), "-c", constant, "--seed", seed,
            "--cache-dense-features", str(cache), "-o", str(folder),
            "--rhythm-checkpoint", str(weights / "rhythm.pt"),
            "--planner-checkpoint", str(weights / "planner.pt"),
            "--checkpoint", str(weights / "placement.pt")]
    if span:
        args += ["--clip-start-bar", str(span.first_bar), "--clip-bars", str(span.bars)]
    print(f"Requested {span}, AudioOffset={chart.audio_offset}, audio={digest}", flush=True)
    generated = generate(args, chart_only=True)
    selected = select_result(generated, outside, span, duration)
    current = resolve_audio(path, folder.name)
    if current != audio or current.stat().st_mtime_ns != original.st_mtime_ns:
        raise ValueError("推理期间音频已切换")
    rows = ["\t".join(map(str, row)) for row in event_rows(selected)]
    lo, hi = (span.start, span.end) if span else (-2147483648, 2147483647)
    print(f"Accepted {len(rows)} events in [{lo}, {hi})", flush=True)
    return "\n".join([f"OK\t{lo}\t{hi}\t{len(rows)}", *rows])


def serve(root: Path, weights: Path):
    ready = root / "ready"
    # A crashed worker may leave a WAIT result. Explicitly fail it rather
    # than let the editor wait for a job the new process will never receive.
    for old in root.glob("*.request"):
        previous = old.with_suffix(".result")
        if previous.is_file() and previous.stat().st_size == 4 and previous.read_bytes() == b"WAIT":
            atomic(previous, "ERROR\nWorker 已重启，请重新提交任务")
    try:
        while True:
            key = uuid.uuid4().hex
            request = root / (key + ".request")
            response = root / (key + ".result")
            atomic(response, "WAIT")
            atomic(ready, key)
            print(f"Shirabe ready: {root}", flush=True)
            while True:
                if request.exists():
                    # Arcade streams UTF-8 directly into the request file. Wait for
                    # the terminator before decoding, including split multibyte text.
                    try:
                        payload = request.read_bytes()
                    except PermissionError:
                        # A Windows sharing violation is possible while Lua
                        # still has the file open. Retry once after the writer closes.
                        time.sleep(.2)
                        payload = request.read_bytes()
                    if payload.endswith(b"\nEND\n"):
                        break
                time.sleep(.2)
            atomic(ready, "BUSY")
            folder = root / key
            folder.mkdir()
            print(f"Generating: {folder}", flush=True)
            with (folder / "worker.log").open("w", encoding="utf-8", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    try:
                        result = run_job(payload[:-4].decode("utf-8-sig"), folder, weights)
                    except Exception as exc:
                        traceback.print_exc()
                        result = f"ERROR\n{str(exc)[:350]}\n{folder / 'worker.log'}"
            print(result.splitlines()[0] if result.startswith("OK") else result, flush=True)
            atomic(response, result)
    finally:
        atomic(ready, "OFFLINE")


def install(arcade: Path, root: Path):
    dest = arcade / "ExternalTools" / "Shirabe.lua"
    if not dest.parent.is_dir():
        raise FileNotFoundError(dest.parent)
    template = Path(__file__).with_name("Shirabe.lua").read_text(encoding="utf-8")
    if dest.exists() and not dest.read_text(encoding="utf-8-sig").startswith("-- Shirabe Alpha bridge"):
        raise FileExistsError(f"Refusing to overwrite unrelated file: {dest}")
    atomic(dest, template.replace("__SHIRABE_ROOT__", root.as_posix() + "/"))
    print(f"Installed {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, help="Install/update Lua tool in this Arcade Alpha directory")
    parser.add_argument("--weights", type=Path, default=CHECKPOINT_DIR)
    args = parser.parse_args()
    root = Path(os.environ["LOCALAPPDATA"]) / "Shirabe" / "arcade"
    root.mkdir(parents=True, exist_ok=True)
    if args.install:
        install(args.install, root)
        if not (root / "ready").exists():
            atomic(root / "ready", "OFFLINE")
        return
    for name in ("rhythm.pt", "planner.pt", "placement.pt"):
        if not (args.weights / name).is_file():
            parser.error(f"Missing {args.weights / name}")
    import msvcrt
    with (root / "lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            serve(root, args.weights.resolve())
        except KeyboardInterrupt:
            print("Shirabe stopped", file=sys.stderr)


if __name__ == "__main__":
    main()

