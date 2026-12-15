#!/usr/bin/env python3
"""Download selected KITTI Odometry files or extract them from a ZIP."""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

DEFAULT_SEQUENCES = ("00", "01", "05")
DEFAULT_REPO_TEMPLATE = "yujie2696/kitti_odometry_{seq}"


def is_selected_kitti_file(
    name: str,
    sequences: set[str],
    repo_sequence: str | None = None,
) -> bool:
    """Match calibration and sensor files for the requested sequence(s)."""
    path = PurePosixPath(name)

    if path.is_absolute() or ".." in path.parts:
        return False

    parts = path.parts
    wanted = {repo_sequence} if repo_sequence else sequences

    # Standard KITTI layout: sequences/00/calib.txt or sequences/00/velodyne/
    for i, part in enumerate(parts):
        if part != "sequences" or i + 1 >= len(parts):
            continue

        seq = parts[i + 1]
        if seq not in wanted or i + 2 >= len(parts):
            continue

        child = parts[i + 2]
        if child == "calib.txt" and i + 3 == len(parts):
            return True
        if child in {"velodyne", "image_2"} and i + 3 < len(parts):
            return True

    # Per-sequence repository layout: velodyne/ or image_2/ at the root.
    # The repo itself identifies the sequence in mirror mode.
    if repo_sequence is not None:
        for i, part in enumerate(parts):
            if part in {"velodyne", "image_2"} and i + 1 < len(parts):
                return True
        if parts[-1] == "calib.txt":
            return True

    return False


def download_from_huggingface(
    repo_template: str,
    repo_type: str,
    dest: Path,
    sequences: set[str],
) -> None:
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        sys.exit("Install the dependency first: python3 -m pip install huggingface_hub")

    api = HfApi()
    repositories = {}

    # Check all requested repositories before starting downloads.
    for seq in sorted(sequences):
        repo_id = repo_template.format(seq=seq)
        print(f"Checking {repo_id}...")
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type)
        except Exception as exc:
            sys.exit(
                f"Could not list files for {repo_id}. It may not exist or may "
                f"not be accessible.\nDetails: {exc}"
            )

        selected = [
            name for name in files
            if is_selected_kitti_file(name, sequences, repo_sequence=seq)
        ]
        if not selected:
            sys.exit(
                f"No matching velodyne, image_2, or calib.txt files found in "
                f"{repo_id}. Its file layout may differ from the expected layout."
            )
        repositories[seq] = (repo_id, selected)

    for seq, (repo_id, selected) in repositories.items():
        target = dest / seq
        print(f"Downloading {len(selected)} selected files from {repo_id}...")
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            allow_patterns=selected,
            local_dir=str(target),
        )
        print(f"Saved sequence {seq} under {target.resolve()}")

    print("Download complete.")


def extract_from_zip(
    archive: Path,
    dest: Path,
    sequences: set[str],
    delete_archive: bool,
) -> None:
    if not archive.is_file():
        sys.exit(f"Archive not found: {archive}")

    dest.mkdir(parents=True, exist_ok=True)
    extracted_count = 0

    try:
        with zipfile.ZipFile(archive) as zf:
            selected = [
                info for info in zf.infolist()
                if not info.is_dir()
                and is_selected_kitti_file(info.filename, sequences)
            ]

            if not selected:
                sys.exit(
                    "No matching files found in the ZIP. Expected paths such as "
                    "sequences/00/velodyne/... or sequences/00/calib.txt."
                )

            print(f"Extracting {len(selected)} files to {dest.resolve()}...")
            resolved_dest = dest.resolve()

            for info in selected:
                relative_path = PurePosixPath(info.filename)
                target = dest.joinpath(*relative_path.parts)
                resolved_target = target.resolve()

                if (
                    resolved_target != resolved_dest
                    and resolved_dest not in resolved_target.parents
                ):
                    raise ValueError(f"Unsafe archive path: {info.filename}")

                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted_count += 1

    except Exception:
        print(
            "Extraction failed. The archive was not deleted; some files may "
            "already have been extracted.",
            file=sys.stderr,
        )
        raise

    print(f"Extracted {extracted_count} files.")

    if delete_archive:
        archive.unlink()
        print(f"Deleted archive: {archive}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download or extract selected KITTI Odometry files."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    mirror = subparsers.add_parser(
        "mirror",
        help="Download selected files from one Hugging Face dataset per sequence.",
    )
    mirror.add_argument(
        "--repo-template",
        default=DEFAULT_REPO_TEMPLATE,
        help=(
            "Repository ID template; use {seq} for the sequence ID "
            "(default: yujie2696/kitti_odometry_{seq})."
        ),
    )
    mirror.add_argument(
        "--repo-type", choices=("dataset", "model"), default="dataset"
    )
    mirror.add_argument("--dest", type=Path, default=Path("kitti_selected"))
    mirror.add_argument(
        "--sequences",
        nargs="+",
        default=DEFAULT_SEQUENCES,
        help="Sequence IDs (default: 00 01 05).",
    )

    archive = subparsers.add_parser(
        "archive", help="Extract matching files from an existing ZIP archive."
    )
    archive.add_argument("--zip", type=Path, required=True)
    archive.add_argument("--dest", type=Path, default=Path("kitti_selected"))
    archive.add_argument(
        "--sequences",
        nargs="+",
        default=DEFAULT_SEQUENCES,
        help="Sequence IDs (default: 00 01 05).",
    )
    archive.add_argument(
        "--delete-archive",
        action="store_true",
        help="Delete the ZIP after successful extraction.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    sequences = set(args.sequences)

    if args.mode == "mirror":
        download_from_huggingface(
            args.repo_template,
            args.repo_type,
            args.dest,
            sequences,
        )
    else:
        extract_from_zip(
            args.zip,
            args.dest,
            sequences,
            args.delete_archive,
        )


if __name__ == "__main__":
    main()
