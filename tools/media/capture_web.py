"""Capture README screenshots and screen recordings of the web app with headless Chrome.

Talks to Chrome over the DevTools protocol (no extra packages): full-resolution PNG
screenshots of each panel, and short screencast clips turned into MP4 and GIF with
ffmpeg. Point it at a running server that is not the served one, e.g. the
``web-capture`` entry of ``.claude/launch.json`` (port 8018, empty scores DB).

Example:
    ./venv/bin/python -m tools.media.capture_web --url http://localhost:8018 --out docs/media/web
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H = 1600, 960


class CDP:
    """Minimal Chrome DevTools Protocol client for one page target."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.n = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.events: asyncio.Queue = asyncio.Queue()
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for raw in self.ws:
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in self.pending:
                self.pending.pop(msg["id"]).set_result(msg)
            elif "method" in msg:
                await self.events.put(msg)

    async def call(self, method: str, **params):
        self.n += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.n] = fut
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        msg = await asyncio.wait_for(fut, 60)
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg.get("result", {})

    async def js(self, expr: str):
        res = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True)
        return res.get("result", {}).get("value")

    async def key(self, key: str, code: str, vk: int) -> None:
        for typ in ("keyDown", "keyUp"):
            await self.call(
                "Input.dispatchKeyEvent",
                type=typ,
                key=key,
                code=code,
                windowsVirtualKeyCode=vk,
            )


async def click_text(cdp: CDP, text: str, role: str = "button,[role=tab]") -> bool:
    expr = (
        f"(() => {{ const els=[...document.querySelectorAll({json.dumps(role)})];"
        f" const el=els.find(e => e.textContent.trim().startsWith({json.dumps(text)}));"
        " if (!el) return false; el.click(); return true; })()"
    )
    return bool(await cdp.js(expr))


async def dismiss(cdp: CDP) -> None:
    """Close the welcome dialog or tour if one is showing."""
    for label in ("Explore on my own", "Skip"):
        if await click_text(cdp, label):
            await asyncio.sleep(0.5)


async def back_to_watch(cdp: CDP) -> None:
    """Leave a Play run (if any) and switch the shared session to Watch mode."""
    await click_text(cdp, "← End run")
    await asyncio.sleep(1)
    await click_text(cdp, "Controls", "[role=tab]")
    await asyncio.sleep(0.5)
    await cdp.js(
        "(() => { const b=[...document.querySelectorAll('button')]"
        ".find(e => e.textContent.trim() === 'Watch'); if (b) b.click(); })()"
    )
    await asyncio.sleep(3)


async def shot(cdp: CDP, path: Path) -> None:
    res = await cdp.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)
    path.write_bytes(base64.b64decode(res["data"]))
    print("shot", path)


async def record(cdp: CDP, seconds: float, frames_dir: Path, during=None) -> list[float]:
    """Record a screencast; returns frame timestamps. ``during`` is an async callable."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    while not cdp.events.empty():
        cdp.events.get_nowait()
    await cdp.call("Page.startScreencast", format="jpeg", quality=88, maxWidth=W, maxHeight=H)
    stamps: list[float] = []
    t_end = time.monotonic() + seconds
    side = asyncio.create_task(during()) if during else None
    while time.monotonic() < t_end:
        try:
            ev = await asyncio.wait_for(cdp.events.get(), 1.0)
        except asyncio.TimeoutError:
            continue
        if ev["method"] != "Page.screencastFrame":
            continue
        p = ev["params"]
        (frames_dir / f"{len(stamps):05d}.jpg").write_bytes(base64.b64decode(p["data"]))
        stamps.append(p["metadata"]["timestamp"])
        await cdp.call("Page.screencastFrameAck", sessionId=p["sessionId"])
    await cdp.call("Page.stopScreencast")
    if side:
        side.cancel()
    print(f"recorded {len(stamps)} frames in {seconds}s")
    return stamps


def encode(frames_dir: Path, stamps: list[float], out_base: Path, gif_width: int) -> None:
    """Encode recorded frames to a constant-rate MP4 and a palette-optimised GIF."""
    concat = frames_dir / "list.txt"
    lines = []
    for i, t in enumerate(stamps):
        dur = (stamps[i + 1] - t) if i + 1 < len(stamps) else 0.05
        lines.append(f"file '{frames_dir / f'{i:05d}.jpg'}'\nduration {max(dur, 0.001):.4f}")
    concat.write_text("\n".join(lines) + "\n")
    mp4 = out_base.with_suffix(".mp4")
    gif = out_base.with_suffix(".gif")
    base = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat)]
    subprocess.run(
        base
        + [
            "-vf",
            "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "24",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    vf = (
        f"fps=10,scale={gif_width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    subprocess.run(base + ["-vf", vf, str(gif)], check=True)
    print(
        "wrote",
        mp4,
        f"{mp4.stat().st_size / 1e6:.1f} MB",
        gif,
        f"{gif.stat().st_size / 1e6:.1f} MB",
    )


async def run(url: str, out: Path, wait_frame: int, clip: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="capture_web_"))
    port = 9333
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={work / 'profile'}",
            f"--window-size={W},{H}",
            "--hide-scrollbars",
            "--force-dark-mode",
            "--no-first-run",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                break
            except OSError:
                await asyncio.sleep(0.2)
        print("chrome up", flush=True)
        page = next(t for t in targets if t["type"] == "page")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=2**26) as ws:
            cdp = CDP(ws)
            await cdp.call("Page.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                width=W,
                height=H,
                deviceScaleFactor=1,
                mobile=False,
            )
            await cdp.call(
                "Emulation.setEmulatedMedia",
                features=[{"name": "prefers-color-scheme", "value": "dark"}],
            )
            await cdp.call("Page.navigate", url=url)
            await asyncio.sleep(2)
            await cdp.js("localStorage.setItem('snake_onboarded','1')")
            await cdp.call("Page.navigate", url=url + "/#controls")
            await asyncio.sleep(1)
            await cdp.call("Page.reload")
            await asyncio.sleep(5)
            print("page loaded", flush=True)
            await dismiss(cdp)
            await back_to_watch(cdp)
            await click_text(cdp, "24 fps")

            # Wait for a later, busier part of the recorded game.
            for _ in range(900):
                fr = await cdp.js(
                    "(() => { const m=document.body.innerText.match(/frame ([\\d,]+)/);"
                    " return m ? +m[1].replace(/,/g, '') : -1; })()"
                )
                if fr is not None and fr >= wait_frame:
                    break
                await asyncio.sleep(2)
            print("watch frame", fr, flush=True)

            await dismiss(cdp)
            for tab, name in [
                ("Controls", "watch_controls"),
                ("Inspector", "watch_inspector"),
                ("Raster", "watch_raster"),
                ("Network", "watch_network"),
                ("Dashboard", "watch_dashboard"),
            ]:
                await click_text(cdp, tab, "[role=tab]")
                await asyncio.sleep(1.5)
                await shot(cdp, out / f"{name}.png")

            await click_text(cdp, "Inspector", "[role=tab]")
            await asyncio.sleep(1)
            st = await record(cdp, clip, work / "watch")
            encode(work / "watch", st, out / "watch_inspector", gif_width=800)

            await click_text(cdp, "Network", "[role=tab]")
            await asyncio.sleep(1)
            st = await record(cdp, clip * 0.6, work / "network")
            encode(work / "network", st, out / "watch_network", gif_width=800)

            # Play: a human-controlled snake (scripted key presses) against the AI.
            await click_text(cdp, "Play", "[role=tab]")
            await asyncio.sleep(1)
            await click_text(cdp, "▶ Start run")
            await asyncio.sleep(3)
            await dismiss(cdp)
            await shot(cdp, out / "play_start.png")

            keys = [
                ("ArrowUp", "ArrowUp", 38),
                ("ArrowRight", "ArrowRight", 39),
                ("ArrowDown", "ArrowDown", 40),
                ("ArrowLeft", "ArrowLeft", 37),
            ]

            async def steer() -> None:
                k = 0
                while True:
                    await cdp.key(*keys[k % 4])
                    k += 1
                    await asyncio.sleep(1.1 + 0.5 * (k % 3))

            st = await record(cdp, clip * 0.8, work / "play", during=steer)
            encode(work / "play", st, out / "play", gif_width=800)
            await shot(cdp, out / "play_end.png")
            await back_to_watch(cdp)
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8018")
    ap.add_argument("--out", default="docs/media/web")
    ap.add_argument("--wait-frame", type=int, default=0, help="wait until Watch reaches frame")
    ap.add_argument("--clip", type=float, default=15.0, help="seconds per Watch clip")
    args = ap.parse_args()
    asyncio.run(run(args.url.rstrip("/"), Path(args.out), args.wait_frame, args.clip))


if __name__ == "__main__":
    main()
