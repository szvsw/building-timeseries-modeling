"""Command-line access to verified research datasets."""

import argparse
from http.client import HTTPException
from pathlib import Path

from .releases import RELEASES, open_release


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="btm")
    commands = parser.add_subparsers(required=True)
    data = commands.add_parser("data", help="Inspect and fetch research datasets")
    actions = data.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="List known releases without contacting their sources")
    for action, help_text in (
        ("inspect", "Read the manifest and estimate the size of a selection"),
        ("fetch", "Download and verify an explicit selection"),
    ):
        cmd = actions.add_parser(action, help=help_text, description=help_text, allow_abbrev=False)
        cmd.add_argument("release", help="Known release name, manifest path or manifest URI")
        cmd.add_argument("--sha256", help="Trusted manifest digest, required for a path or URI")
        cmd.add_argument("--cache", type=Path, help="Override the cache directory")
        cmd.add_argument("--offline", action="store_true", help="Use only verified cached files")
        select = cmd.add_mutually_exclusive_group(required=action == "fetch")
        select.add_argument("--all", action="store_true", help="Select the complete release")
        select.add_argument("--path", action="append", help="Relative file path (repeatable)")
        select.add_argument("--metadata-only", action="store_true", help="Skip hourly targets")
        select.add_argument("--location", help="Historical weather location ID or 'all'")
        cmd.add_argument("--periods", nargs="+", choices=("current", "mid", "late", "all"))
        cmd.add_argument("--states", nargs="+", choices=("baseline", "upgraded", "all"))
        if action == "fetch":
            cmd.add_argument("--workers", type=int, default=8, help="Concurrent downloads (8)")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.action == "list":
        for name, (uri, digest) in RELEASES.items():
            print(f"{name}  {uri}  SHA-256 {digest}")
        return

    if (args.periods or args.states) and args.location is None:
        parser.error("--periods and --states require --location")
    if args.action == "fetch" and args.workers < 1:
        parser.error("--workers must be positive")
    unfiltered = args.path is None and args.location is None and not args.metadata_only
    try:
        release = open_release(
            args.release, sha256=args.sha256, cache=args.cache, offline=args.offline
        )
        selection = release.select(
            paths=args.path or (),
            location=args.location,
            periods=args.periods or (),
            states=args.states or (),
            metadata_only=args.metadata_only,
            all_files=args.all or (args.action == "inspect" and unfiltered),
        )
        print(f"Manifest SHA-256 {release.sha256}")
        count = len(selection.files)
        noun = "file" if count == 1 else "files"
        print(f"Selected {count} {noun} ({selection.size} bytes)", flush=True)
        if args.action == "fetch":
            print(selection.fetch(workers=args.workers))
    except (ValueError, OSError, RuntimeError, ImportError, HTTPException) as error:
        parser.exit(1, f"btm data {args.action}: {error}\n")
