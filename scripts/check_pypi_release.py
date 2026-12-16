"""Guard release retries against mismatched or yanked immutable PyPI artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen


def check_existing(
    local: dict[str, str], remote: list[dict[str, Any]],
) -> tuple[bool, bool]:
    """Return (any existing, all existing); refuse files with a different digest."""
    matched: set[str] = set()
    for entry in remote:
        name = entry["filename"]
        if name not in local or entry.get("yanked") or entry["digests"]["sha256"] != local[name]:
            raise ValueError(f"Existing PyPI artifact {name!r} is unexpected, yanked or different.")
        matched.add(name)
    return bool(matched), matched == local.keys()


def main(version: str, dist: Path) -> None:
    local = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in dist.iterdir() if file.is_file()
    }
    if not local:
        raise ValueError("No distribution artifacts found.")
    url = f"https://pypi.org/pypi/astscribe/{quote(version, safe='')}/json"
    try:
        with urlopen(url, timeout=30) as response:
            remote = json.load(response)["urls"]
    except HTTPError as exc:
        if exc.code != 404:
            raise
        remote = []
    existing, complete = check_existing(local, remote)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"existing={str(existing).lower()}", file=output)
        print(f"complete={str(complete).lower()}", file=output)
    print(f"PyPI artifact check: existing={existing}, complete={complete}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
