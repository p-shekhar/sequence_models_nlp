#!/usr/bin/env python3
"""Download WikiText-2 language modeling text splits.

This script downloads:
- wiki.train.tokens
- wiki.valid.tokens
- wiki.test.tokens

Default output directory: data/wikitext-2
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path


WIKITEXT2_MIRRORS: dict[str, list[str]] = {
    "wiki.train.tokens": [
        "https://raw.githubusercontent.com/salesforce/awd-lstm-lm/master/data/wikitext-2/train.txt",
        "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/train.txt",
    ],
    "wiki.valid.tokens": [
        "https://raw.githubusercontent.com/salesforce/awd-lstm-lm/master/data/wikitext-2/valid.txt",
        "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/valid.txt",
    ],
    "wiki.test.tokens": [
        "https://raw.githubusercontent.com/salesforce/awd-lstm-lm/master/data/wikitext-2/test.txt",
        "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/test.txt",
    ],
}


def _download_bytes(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "cool-embeddings/wikitext2-downloader"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _count_tokens(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").split())


def download_file(filename: str, urls: list[str], output_dir: Path, timeout: float) -> None:
    errors: list[str] = []
    for url in urls:
        try:
            data = _download_bytes(url, timeout=timeout)
            destination = output_dir / filename
            destination.write_bytes(data)
            print(f"[ok] {filename} ({len(data)} bytes) <- {url}")
            return
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            errors.append(f"{url} -> {exc}")

    error_text = "\n".join(errors)
    raise RuntimeError(f"Failed to download {filename} from all mirrors:\n{error_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download WikiText-2 train/valid/test text files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/wikitext-2"),
        help="Directory to write WikiText-2 files (default: data/wikitext-2).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even if they already exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Output directory: {output_dir.resolve()}")
    failures = 0
    for filename, urls in WIKITEXT2_MIRRORS.items():
        destination = output_dir / filename
        if destination.exists() and not args.force:
            print(f"[skip] {filename} already exists (use --force to redownload)")
            continue
        try:
            download_file(filename=filename, urls=urls, output_dir=output_dir, timeout=args.timeout)
        except RuntimeError as exc:
            failures += 1
            print(f"[err] {exc}", file=sys.stderr)

    if failures > 0:
        print(f"[done] Completed with {failures} failure(s).", file=sys.stderr)
        return 1

    total_tokens = 0
    print("[tokens]")
    for filename in sorted(WIKITEXT2_MIRRORS):
        path = output_dir / filename
        token_count = _count_tokens(path)
        total_tokens += token_count
        print(f"{filename}: {token_count}")
    print(f"total: {total_tokens}")

    print("[done] WikiText-2 dataset is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
