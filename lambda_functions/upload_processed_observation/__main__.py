"""CLI for uploading already-processed observation artifacts to R2/D1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from upload_processed_observation import (
    DEFAULT_FILES,
    InputValidationError,
    MetadataValidationError,
    UploadProcessedObservationError,
    UploadRequest,
    upload_processed_observation,
    validate_input,
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Upload pre-processed temperature artifacts to R2/D1.")
    p.add_argument("--source", choices=("ecostress", "landsat"), required=True)
    p.add_argument("--feature", required=True)
    p.add_argument("--location", default="lake")
    p.add_argument("--date", required=True)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--bucket-name")
    p.add_argument("--force", action="store_true")
    p.add_argument("--confirm-write", action="store_true")
    for kind, default in DEFAULT_FILES.items():
        alias = (f"--{kind}-png",) if kind in {"relative", "fixed", "gray"} else ()
        p.add_argument(f"--{kind}", *alias, default=default)
    return p


def main(argv: list[str] | None = None) -> int:
    for env in (Path(__file__).resolve().parents[2] / ".env", Path(".env")):
        if env.is_file():
            load_dotenv(env)

    args = parser().parse_args(argv)
    request = UploadRequest(
        source=args.source,
        name=args.feature,
        location=args.location,
        date=args.date,
        input_dir=args.input_dir,
        dry_run=not args.confirm_write,
        force=args.force,
        bucket_name=args.bucket_name,
        filenames={kind: getattr(args, kind) for kind in DEFAULT_FILES},
    )

    try:
        if request.dry_run:
            keys, _, _ = validate_input(request)
            print("Dry run. No remote writes will be performed.")
            print(json.dumps(keys.__dict__, indent=2, sort_keys=True))
            print("Re-run with --confirm-write to upload these artifacts.")
        else:
            result = upload_processed_observation(request)
            print(json.dumps({
                "feature_id": result.keys.feature_id,
                "parquet": result.keys.parquet,
                "uploaded_keys": result.uploaded_keys,
            }, indent=2, sort_keys=True))
        return 0
    except (InputValidationError, MetadataValidationError, UploadProcessedObservationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
