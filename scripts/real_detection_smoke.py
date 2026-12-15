#!/usr/bin/env python3
"""Real detector smoke test: YOLO -> detections.json.

This is the product slice check, not a fake-tool test. It requires the
downloaded model and a real image.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detection import detect_objects


async def main() -> int:
    parser = argparse.ArgumentParser(description="Run the real detector on an image")
    parser.add_argument("image")
    parser.add_argument("--out", default="detections.json")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=10)
    args = parser.parse_args()

    result = await detect_objects(
        args.image,
        confidence=args.confidence,
        max_detections=args.max_det,
    )
    if not result.get("success"):
        print(f"FAILED: {result.get('error')}")
        return 1
    detections = result.get("detections", [])
    if result.get("count") != len(detections):
        print(f"FAILED: count {result.get('count')} != detections {len(detections)}")
        return 1

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "image_path": args.image,
                "count": len(detections),
                "detections": detections,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"OK: {len(detections)} detection(s) -> {output}")
    for det in detections:
        print(f"  - {det['class_name']}: {det['confidence']:.3f} {det['bbox']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
