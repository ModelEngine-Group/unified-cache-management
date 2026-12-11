#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Check that self-developed UCM sources carry the Huawei copyright header.

Scope: source and build files under ucm/ plus a few root build files.  The
patch directories and ucm/sandbox/ are out of scope.

Code that is not self-developed does not get our header.  It is exempted in
one of two ways:

1. The file keeps its own third-party notice (SPDX identifier or a copyright
   line that is not ours).  Detected automatically.
2. The file is listed in scripts/copyright_exemptions.txt, which is the
   channel for importing third-party code whose notice was dropped.

Usage:
    python3 scripts/check_copyright_headers.py            # scan the whole repo
    python3 scripts/check_copyright_headers.py <files...> # scan the given files

Exit code is 1 when at least one file is missing the header.
"""

from __future__ import annotations

import datetime
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXEMPTIONS_FILE = os.path.join(REPO_ROOT, "scripts", "copyright_exemptions.txt")

# Files scanned when no explicit file list is given.  Anything outside of this
# scope (toolkit/, test/, docs/, kv_semantics/, .github/, ...) is not enforced
# yet; extend the tuples when those trees are cleaned up.
SCAN_DIRS = ("ucm/",)
SCAN_FILES = ("CMakeLists.txt", "install.sh", "format.sh", "pyproject.toml")

CODE_FILE = re.compile(r"\.(py|sh|cc|cpp|h|hpp|cu|c|cmake|toml)$|(^|/)CMakeLists\.txt$")

# Directories that are not self-developed code and stay out of scope.
EXCLUDED_PATHS = (
    r"^ucm/sandbox/",
    r"^ucm/integration/[^/]+/patch/",
)

EXCLUDED = tuple(re.compile(pattern) for pattern in EXCLUDED_PATHS)

HEADER_WINDOW = 20

# A file passes when "copyright" and "huawei" show up on one line in the header
# window.  Deliberately loose: old MIT blocks, vendor-style notices and the
# short header all count, only a missing header fails.
DETECT = re.compile(r"copyright.*huawei|huawei.*copyright", re.IGNORECASE)

# A file without our header is third-party code when it carries its own
# notice: an SPDX identifier or a copyright line that is not ours.
THIRD_PARTY = re.compile(
    r"SPDX-License-Identifier"
    r"|SPDX-FileCopyrightText"
    r"|Copyright\s*\(c\)\s*\d{4}(-\d{4})?\s+(?!Huawei)[A-Z]"
    r"|Copyright\s+contributors",
    re.IGNORECASE,
)

COMMENT = {".py": "#", ".sh": "#", ".cmake": "#", ".toml": "#"}


def comment_prefix(path: str) -> str:
    if os.path.basename(path) == "CMakeLists.txt":
        return "#"
    return COMMENT.get(os.path.splitext(path)[1], "//")


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode != 0:
        sys.exit("error: 'git ls-files' failed, run this check inside the repository")
    return [line for line in result.stdout.splitlines() if line]


def read_exemptions() -> list[str]:
    """Paths declared as third-party in scripts/copyright_exemptions.txt."""
    if not os.path.exists(EXEMPTIONS_FILE):
        return []
    entries = []
    with open(EXEMPTIONS_FILE, "r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            if line:
                entries.append(line.replace(os.sep, "/"))
    return entries


def in_scope(path: str) -> bool:
    if not CODE_FILE.search(path):
        return False
    if path in SCAN_FILES:
        return True
    return any(path.startswith(directory) for directory in SCAN_DIRS)


def is_excluded(path: str) -> bool:
    return any(pattern.match(path) for pattern in EXCLUDED)


def read_header(path: str) -> str | None:
    """Return the first lines, or None for empty / whitespace-only files."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        lines = [next(handle, "") for _ in range(HEADER_WINDOW)]
    text = "".join(lines)
    if not text.strip():
        return None
    return text


def main(argv: list[str]) -> int:
    candidates = argv or tracked_files()
    exemptions = read_exemptions()

    checked = 0
    missing: list[str] = []
    unreadable: list[str] = []

    for path in candidates:
        # Git hands out POSIX paths; normalize for direct calls on Windows so
        # the scope and exclusion patterns keep working.
        path = path.replace(os.sep, "/")
        if path.startswith("./"):
            path = path[2:]
        if not in_scope(path) or is_excluded(path):
            continue
        if not os.path.exists(path):
            continue

        try:
            text = read_header(path)
        except OSError as error:
            print(f"error: {path}: cannot read file ({error})")
            unreadable.append(path)
            continue
        if text is None:
            continue

        checked += 1
        if DETECT.search(text):
            continue

        # No header of ours: fine for third-party code, declared either in the
        # file itself or in the exemption list.
        if path in exemptions or THIRD_PARTY.search(text):
            continue

        missing.append(path)

    # Exemptions that no longer apply should be dropped from the list.
    if not argv:
        tracked = set(candidates)
        for path in exemptions:
            if not os.path.exists(path):
                print(f"warning: stale exemption, please remove it: {path}")
            elif path in tracked:
                try:
                    text = read_header(path)
                except OSError:
                    continue
                if text is not None and DETECT.search(text):
                    print(f"warning: stale exemption, please remove it: {path}")

    if not argv and checked == 0:
        print(
            "copyright headers: no file matched the scope, run this from the repo root"
        )
        return 1

    if unreadable:
        print()
        for path in unreadable:
            print(f"::error file={path}::cannot read file, header not verified")

    if not missing and not unreadable:
        print(f"copyright headers: OK ({checked} file(s) checked)")
        return 0

    year = datetime.date.today().year
    print()
    for path in missing:
        prefix = comment_prefix(path)
        print(
            f"::error file={path}::missing Huawei copyright header; expected first line: "
            f"'{prefix} Copyright (c) Huawei Technologies Co., Ltd. {year}. All rights reserved.'"
        )
    print()
    print(
        f"copyright headers: {len(missing)} file(s) missing the Huawei copyright header."
        "\nSelf-developed code needs the header. Third-party code keeps its own notice,"
        "\nor is declared in scripts/copyright_exemptions.txt."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
