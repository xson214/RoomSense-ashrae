import argparse
from datetime import datetime
from pathlib import Path

from .config import DEFAULT, load_config


def main():
    parser = argparse.ArgumentParser(description="RoomSense — occupancy JSON and annotated MP4 for video files")
    parser.add_argument("source", help="video file, directory of video files, or RTSP URL")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--json-only", action="store_true", help="skip the annotated MP4 for video files")
    parser.add_argument("--window-s", type=float, help="offline default: one window per file")
    parser.add_argument("--start", type=datetime.fromisoformat, help="ISO 8601 recording start with timezone")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0")
    args = parser.parse_args()
    if args.window_s is not None and not (0.001 <= args.window_s < float("inf")):
        parser.error("--window-s must be finite and at least 0.001")
    if args.start and (args.start.tzinfo is None or args.start.utcoffset() is None):
        parser.error("--start requires a timezone")
    sources = [args.source]
    if not args.source.lower().startswith(("rtsp://", "rtsps://")):
        path = Path(args.source)
        if path.is_dir():
            sources = sorted(
                str(p)
                for p in path.iterdir()
                if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"}
            )
            if len(sources) != len({Path(p).stem.casefold() for p in sources}):
                parser.error("duplicate video stems; use separate output folders")
        if not sources or not all(Path(p).is_file() for p in sources):
            parser.error("no input videos found")
    cfg = load_config(args.config)
    from .pipeline import Pipeline

    pipeline = Pipeline(cfg, args.device)
    for src in sources:
        pipeline.process(src, args.out, args.window_s, args.start, json_only=args.json_only)


if __name__ == "__main__":
    main()
