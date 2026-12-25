"""Preview MedIns-3D images with optional hand and instrument annotations.

Requires Python 3 and Pillow. Examples:
    python visualize.py images/
    python visualize.py frame.jpg --scene frame_scene.json --output preview.png

A folder preview shows up to 12 images. For each image, a matching
<stem>_scene.json next to the image is used automatically if present.
"""

import argparse
import json
import math
from itertools import islice
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def draw_scene(image, scene):
    """Draw palms, instrument axes and matching links in image coordinates."""
    draw = ImageDraw.Draw(image)
    width = max(2, round(min(image.size) / 250))
    palms = {}
    for index, hand in enumerate(scene.get("hands", [])):
        if hand.get("palm_2d") is not None:
            palms[hand.get("id", index)] = tuple(hand["palm_2d"])

    links = scene.get("alignments", [])
    for index, tool in enumerate(scene.get("instruments", [])):
        if not tool.get("valid", True) or tool.get("center_2d") is None:
            continue
        x, y = tool["center_2d"]
        link = links[index] if index < len(links) else {}
        palm = palms.get(link.get("hand_id"))
        if link.get("valid") and palm is not None:
            draw.line([(x, y), palm], fill="#42baff", width=width)

        dx, dy = tool.get("axis_2d", (0, 0))
        if dx or dy:
            angle = math.atan2(dy, dx)
            length = min(image.size) * 0.12
            tip = (x + length * math.cos(angle), y + length * math.sin(angle))
            draw.line([(x, y), tip], fill="#40ee9f", width=width)
            for offset in (-0.5, 0.5):
                tail = (tip[0] - 4 * width * math.cos(angle + offset),
                        tip[1] - 4 * width * math.sin(angle + offset))
                draw.line([tip, tail], fill="#40ee9f", width=width)
        r = 2 * width
        draw.ellipse((x - r, y - r, x + r, y + r), fill="#40ee9f", outline="black")

    for x, y in palms.values():
        r = 2 * width
        draw.ellipse((x - r, y - r, x + r, y + r), fill="#42baff", outline="black")


def render(path, scene_path=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if scene_path is None:
        scene_path = path.with_name(path.stem + "_scene.json")
        if not scene_path.exists():
            return image
    draw_scene(image, json.loads(scene_path.read_text(encoding="utf-8")))
    return image


def contact_sheet(folder):
    images = (p for p in folder.rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file())
    paths = sorted(islice(images, 12))
    if not paths:
        raise ValueError(f"No JPEG or PNG images found in {folder}")
    cols = min(3, len(paths))
    sheet = Image.new("RGB", (cols * 400, math.ceil(len(paths) / cols) * 300), "#161b22")
    for i, path in enumerate(paths):
        tile = ImageOps.contain(render(path), (392, 292))
        x = (i % cols) * 400 + (400 - tile.width) // 2
        y = (i // cols) * 300 + (300 - tile.height) // 2
        sheet.paste(tile, (x, y))
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="Image or dataset folder")
    parser.add_argument("--scene", type=Path, help="Scene JSON for a single image")
    parser.add_argument("--output", type=Path, help="Save to a new PNG file instead of opening a viewer")
    args = parser.parse_args()
    if args.path.is_dir() and args.scene:
        parser.error("--scene requires a single image")
    try:
        result = contact_sheet(args.path) if args.path.is_dir() else render(args.path, args.scene)
        if args.output:
            if args.output.suffix.lower() != ".png":
                parser.error("--output must end in .png")
            with args.output.open("xb") as out:
                result.save(out, format="PNG")
        else:
            result.show()
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
