"""Assemble smooth animated GIFs (Dark Mode Circular Wipe + Language Evolution) and mid-wipe PNG."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SHOTS_DIR = ROOT / "docs" / "screenshots"
FRAMES_DIR = SHOTS_DIR / "_frames"


def ease_in_out(t: float) -> float:
    """Cubic ease-in-out matching the CSS View Transition curve."""
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def build_dark_mode_wipe_assets(cx: int = 1322, cy: int = 32) -> None:
    """Build docs/screenshots/dark_mode_wipe_mid.png and docs/screenshots/dark_mode_wipe.gif."""
    light_img = Image.open(SHOTS_DIR / "overview_light.png").convert("RGB")
    dark_img = Image.open(SHOTS_DIR / "overview_dark.png").convert("RGB")

    w, h = light_img.size
    max_r = math.hypot(max(cx, w - cx), max(cy, h - cy))

    light_arr = np.asarray(light_img, dtype=np.uint8)
    dark_arr = np.asarray(dark_img, dtype=np.uint8)

    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    def render_frame(radius: float, dst_is_dark: bool) -> Image.Image:
        mask = dist <= radius
        if dst_is_dark:
            blended = np.where(mask[:, :, None], dark_arr, light_arr)
        else:
            blended = np.where(mask[:, :, None], light_arr, dark_arr)
        # Subtle crisp 2px OKLCH-accent ring along the expanding wipe edge
        ring = np.abs(dist - radius) <= 1.8
        if radius > 4 and radius < max_r - 2:
            ring_col = np.array([128, 152, 245], dtype=np.uint8) if dst_is_dark else np.array([82, 108, 224], dtype=np.uint8)
            blended = np.where(ring[:, :, None], ring_col, blended)
        return Image.fromarray(blended)

    # Save full-res mid-transition PNG (48% radius)
    mid_img = render_frame(max_r * 0.48, dst_is_dark=True)
    mid_img.save(SHOTS_DIR / "dark_mode_wipe_mid.png", optimize=True)

    # Assemble smooth 960x600 looping GIF: light -> circular wipe to dark -> hold -> wipe back to light
    gif_size = (960, 600)
    frames: list[Image.Image] = []
    durations: list[int] = []

    # Hold light
    frames.append(light_img.resize(gif_size, Image.Resampling.LANCZOS))
    durations.append(700)

    # Wipe Light -> Dark (14 frames)
    for step in range(1, 15):
        r = max_r * ease_in_out(step / 14.0)
        frames.append(render_frame(r, dst_is_dark=True).resize(gif_size, Image.Resampling.LANCZOS))
        durations.append(50)

    # Hold dark
    frames.append(dark_img.resize(gif_size, Image.Resampling.LANCZOS))
    durations.append(900)

    # Wipe Dark -> Light (14 frames)
    for step in range(1, 15):
        r = max_r * ease_in_out(step / 14.0)
        frames.append(render_frame(r, dst_is_dark=False).resize(gif_size, Image.Resampling.LANCZOS))
        durations.append(50)

    pal_frames = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal_frames[0].save(
        SHOTS_DIR / "dark_mode_wipe.gif",
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def build_language_evolution_gif() -> None:
    """Build docs/screenshots/language_evolution.gif from captured Gen 0..Gen 7 Language Lab frames."""
    frame_paths = sorted(FRAMES_DIR.glob("evo_gen_*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No evo_gen_*.png frames found in {FRAMES_DIR}")

    gif_size = (960, 600)
    frames: list[Image.Image] = []
    durations: list[int] = []

    for idx, p in enumerate(frame_paths):
        img = Image.open(p).convert("RGB").resize(gif_size, Image.Resampling.LANCZOS)
        frames.append(img.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
        durations.append(1200 if idx in (0, len(frame_paths) - 1) else 750)

    frames[0].save(
        SHOTS_DIR / "language_evolution.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    # Remove temporary scratch frame directory so docs/screenshots stays spotless
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)


def main() -> int:
    build_dark_mode_wipe_assets()
    build_language_evolution_gif()
    assets = sorted(SHOTS_DIR.glob("*"))
    print(f"Generated GIFs & verified {len(assets)} total visual assets in {SHOTS_DIR}:")
    for a in assets:
        if a.is_file():
            print(f"  - {a.name} ({a.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
