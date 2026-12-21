"""Small run-record helpers, separate from inference artifact contents."""

import json
from datetime import UTC, datetime
from pathlib import Path
from time import sleep


def replace_file(source: Path, destination: Path) -> None:
    for attempt in range(8):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 7:
                raise
            sleep(0.05 * (attempt + 1))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    replace_file(temporary, path)


def append_json(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def status(output: Path, state: str, **details: object) -> None:
    write_json(
        output / "status.json",
        {"state": state, "updated_at": datetime.now(UTC).isoformat(), **details},
    )
