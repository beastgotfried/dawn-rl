"""Create a small synthetic frame for the Parsewave smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def create_frame(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1080, 720), (165, 220, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 600, 1080, 720), fill=(95, 180, 72))
    draw.line((140, 510, 210, 570), fill=(125, 75, 40), width=10)
    draw.line((280, 510, 210, 570), fill=(125, 75, 40), width=10)
    draw.ellipse((180, 500, 240, 560), fill=(220, 45, 35), outline=(30, 30, 30), width=3)
    draw.rectangle((760, 470, 840, 540), fill=(210, 170, 95), outline=(40, 40, 40), width=3)
    draw.ellipse((785, 420, 845, 480), fill=(100, 205, 75), outline=(30, 100, 30), width=3)
    draw.ellipse((800, 438, 808, 446), fill="black")
    draw.ellipse((822, 438, 830, 446), fill="black")
    draw.text((30, 30), "Synthetic Angry Birds shot-planning frame", fill=(20, 20, 40))
    image.save(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(create_frame(args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
