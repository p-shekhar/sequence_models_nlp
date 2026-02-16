#!/usr/bin/env python3
"""Download WikiText-103 language modeling text splits.

This script downloads:
- wiki.train.tokens
- wiki.valid.tokens
- wiki.test.tokens

Default output directory: data/wikitext-103
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


WIKITEXT103_ARCHIVE_URLS: list[str] = [
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-v1.zip",
    "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-v1.zip",
    # Community mirror for the raw variant when official word-level links are unavailable.
    "https://huggingface.co/datasets/mattdangerw/wikitext-103-raw/resolve/main/wikitext-103-raw-v1.zip",
]
SPLITS: tuple[str, ...] = ("train", "valid", "test")


def _download_bytes(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "cool-embeddings/wikitext103-downloader"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _count_tokens(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").split())


def _extract_split(archive_bytes: bytes, split: str) -> tuple[bytes, str]:
    members = (
        f"wikitext-103/wiki.{split}.tokens",
        f"wikitext-103-raw/wiki.{split}.raw",
    )
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        for member in members:
            try:
                with zf.open(member) as infile:
                    return infile.read(), member
            except KeyError:
                continue
        raise RuntimeError(
            "Archive missing expected members for split "
            f"{split!r}: {', '.join(members)}"
        )


def _download_and_extract(output_dir: Path, timeout: float) -> None:
    errors: list[str] = []
    for url in WIKITEXT103_ARCHIVE_URLS:
        try:
            archive_bytes = _download_bytes(url, timeout=timeout)
            print(f"[ok] downloaded archive ({len(archive_bytes)} bytes) <- {url}")
            for split in SPLITS:
                data, source_member = _extract_split(archive_bytes, split=split)
                filename = f"wiki.{split}.tokens"
                destination = output_dir / filename
                destination.write_bytes(data)
                print(f"[ok] wrote {filename} ({len(data)} bytes)")
                if source_member.endswith(".raw"):
                    print(
                        f"[warn] Source split came from raw variant ({source_member}); "
                        f"saved as {filename} for compatibility."
                    )
            return
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            zipfile.BadZipFile,
            RuntimeError,
        ) as exc:
            errors.append(f"{url} -> {exc}")

    error_text = "\n".join(errors)
    raise RuntimeError(f"Failed to download/extract WikiText-103 from all mirrors:\n{error_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download WikiText-103 train/valid/test text files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/wikitext-103"),
        help="Directory to write WikiText-103 files (default: data/wikitext-103).",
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
    expected_files = [output_dir / f"wiki.{split}.tokens" for split in SPLITS]
    if all(path.exists() for path in expected_files) and not args.force:
        print("[skip] All WikiText-103 files already exist (use --force to redownload)")
    else:
        try:
            _download_and_extract(output_dir=output_dir, timeout=args.timeout)
        except RuntimeError as exc:
            print(f"[err] {exc}", file=sys.stderr)
            print("[done] Completed with failures.", file=sys.stderr)
            return 1

    total_tokens = 0
    print("[tokens]")
    for split in SPLITS:
        filename = f"wiki.{split}.tokens"
        path = output_dir / filename
        token_count = _count_tokens(path)
        total_tokens += token_count
        print(f"{filename}: {token_count}")
    print(f"total: {total_tokens}")

    print("[done] WikiText-103 dataset is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
