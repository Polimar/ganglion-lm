"""``ganglion-train`` command-line entry point.

Exposes the three training-plane stages referenced by the ganglion-lm spec:
``partition``, ``train`` and ``export``. The unified Rust ``ganglion`` CLI shells
out to these subcommands so users get a single workflow.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__, export, partition, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ganglion-train",
        description="ganglion-lm training plane (partition / train / export).",
    )
    parser.add_argument("--version", action="version", version=f"ganglion-train {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_part = sub.add_parser("partition", help="cluster the corpus into semantic shards")
    p_part.add_argument("--data", required=True, help="input corpus (.jsonl)")
    p_part.add_argument("--topology", required=True, help="topology YAML")
    p_part.add_argument("--out", default="data/", help="output directory")

    p_train = sub.add_parser("train", help="build Phase-A retrieval specialists")
    p_train.add_argument("--topology", required=True, help="topology YAML")
    p_train.add_argument("--data", default="data/", help="partition directory")
    p_train.add_argument("--out", default="checkpoints/", help="checkpoint directory")

    p_export = sub.add_parser("export", help="assemble a deployable artifact")
    p_export.add_argument("--checkpoint", default="checkpoints/", help="checkpoint directory")
    p_export.add_argument("--output", required=True, help="artifact output directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "partition":
            partition.run(args.data, args.topology, args.out)
        elif args.command == "train":
            train.run(args.topology, args.data, args.out)
        elif args.command == "export":
            export.run(args.checkpoint, args.output)
        else:  # pragma: no cover - argparse enforces choices
            raise SystemExit(2)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
