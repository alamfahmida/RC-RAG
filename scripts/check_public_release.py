#!/usr/bin/env python3
from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".env",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".svg",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SECRET_PATTERNS = {
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "Google API key": re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "private workspace path": re.compile(r"/storage[0-9]*/home/|/home/[a-z][a-z0-9_-]+/"),
}
INFORMAL_COMMENT = re.compile(
    r"^\s*#.*(?:llama generated|chatgpt|i added|i commented|following line i|till this part)",
    re.IGNORECASE | re.MULTILINE,
)


def main() -> int:
    failures: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT)
        if path.stat().st_size > 50 * 1024 * 1024:
            failures.append(f"large file (>50 MiB): {relative}")
        is_compressed_jsonl = path.name.endswith(".jsonl.gz")
        if (
            path.suffix.lower() not in TEXT_SUFFIXES
            and path.name != ".env.example"
            and not is_compressed_jsonl
        ):
            continue
        try:
            if is_compressed_jsonl:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    text = handle.read()
            else:
                text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                failures.append(f"{label}: {relative}")
        if path.suffix == ".py" and INFORMAL_COMMENT.search(text):
            failures.append(f"informal development comment: {relative}")

    if failures:
        print("Public-release audit failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("Public-release audit passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
