"""Upload pre-processed observation artifacts into the frontend data contract."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from common.dates import to_iso_datetime
from common.metadata import insert_metadata_to_d1
from common.storage import get_r2_backend, upload_to_r2
from d1 import log_job_to_d1, query_d1

PREFIX = {"ecostress": "ECO", "landsat": "LANDSAT"}
DEFAULT_FILES = dict(
    tif="filter.tif",
    relative="relative.png",
    fixed="fixed.png",
    gray="gray.png",
    parquet="data.parquet",
    metadata="metadata.json",
)
CONTENT_TYPES = dict(
    tif="image/tiff",
    relative="image/png",
    fixed="image/png",
    gray="image/png",
    metadata="application/json",
    parquet="application/octet-stream",
)
REQUIRED_META = (
    "min_temp max_temp mean_temp median_temp std_dev data_points "
    "water_pixel_count land_pixel_count filter_stats pixel_size pixel_size_x "
    "source_crs transform.a transform.b transform.c transform.d transform.e transform.f"
).split()


class UploadProcessedObservationError(Exception):
    pass


class MetadataValidationError(UploadProcessedObservationError):
    pass


class InputValidationError(UploadProcessedObservationError):
    pass


class ExistingObservationError(UploadProcessedObservationError):
    pass


@dataclass(frozen=True)
class ObjectKeys:
    feature_id: str
    tif: str
    pngs: dict[str, str]
    metadata_json: str
    parquet: str


@dataclass(frozen=True)
class UploadRequest:
    source: str
    name: str
    location: str
    date: str
    input_dir: Path
    dry_run: bool = True
    force: bool = False
    bucket_name: str | None = None
    filenames: Mapping[str, str] | None = None


@dataclass(frozen=True)
class UploadResult:
    dry_run: bool
    keys: ObjectKeys
    uploaded_keys: list[str]


def build_object_keys(*, source: str, name: str, location: str, date: str) -> ObjectKeys:
    try:
        prefix = PREFIX[source]
    except KeyError as exc:
        raise InputValidationError("source must be 'ecostress' or 'landsat'") from exc

    iso = to_iso_datetime(date)
    day, year = iso[:10], iso[:4]
    base_dir = f"{prefix}/{name}/{location}"
    base = f"{name}_{location}_{day}_filter"
    return ObjectKeys(
        feature_id=name if location == "lake" else f"{name}/{location}",
        tif=f"{base_dir}/{base}.tif",
        pngs={scale: f"{base_dir}/{base}_{scale}.png" for scale in ("relative", "fixed", "gray")},
        metadata_json=f"{base_dir}/metadata/{base}_metadata.json",
        parquet=f"{base_dir}/{name}_{location}_{year}.parquet",
    )


def _require(metadata: dict, dotted: str) -> None:
    cur = metadata
    for part in dotted.split("."):
        if not isinstance(cur, dict) or cur.get(part) is None:
            raise MetadataValidationError(f"metadata.json is missing required field {dotted}")
        cur = cur[part]


def _metadata(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MetadataValidationError(f"Invalid JSON in {path}") from exc
    if not isinstance(data, dict):
        raise MetadataValidationError("metadata.json must contain a JSON object")
    for field in REQUIRED_META:
        _require(data, field)
    return data


def validate_input(request: UploadRequest) -> tuple[ObjectKeys, dict, dict[str, Path]]:
    root = Path(request.input_dir)
    if not root.is_dir():
        raise InputValidationError(f"input directory does not exist: {root}")

    names = DEFAULT_FILES | dict(request.filenames or {})
    paths = {kind: root / filename for kind, filename in names.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise InputValidationError("missing required input file(s): " + ", ".join(missing))

    return (
        build_object_keys(
            source=request.source,
            name=request.name,
            location=request.location,
            date=request.date,
        ),
        _metadata(paths["metadata"]),
        paths,
    )


def _rows(result: dict) -> list[dict]:
    try:
        rows = result.get("result", [{}])[0].get("results", [])  # type: ignore[index]
        return rows if isinstance(rows, list) else []
    except (AttributeError, IndexError, TypeError, KeyError):
        return []


def _exists(feature_id: str, date: str) -> bool:
    return bool(
        _rows(
            query_d1(
                "SELECT date FROM temperature_metadata WHERE feature_id = ? AND date = ? LIMIT 1",
                [feature_id, to_iso_datetime(date)],
                fatal=False,
            )
        )
    )


def upload_processed_observation(request: UploadRequest) -> UploadResult:
    keys, metadata, files = validate_input(request)
    if request.dry_run:
        return UploadResult(True, keys, [])
    if not request.force and _exists(keys.feature_id, request.date):
        raise ExistingObservationError(
            f"observation already exists for {keys.feature_id} at {to_iso_datetime(request.date)}"
        )

    job_type = f"{request.source}_upload"
    started = time.time()
    uploaded: list[str] = []
    log_job_to_d1(job_type=job_type, feature_id=keys.feature_id, date=request.date, status="started", fatal=False)

    status, error = "success", None
    try:
        r2 = get_r2_backend()
        bucket = request.bucket_name or os.environ.get("R2_BUCKET_NAME", "multitifs")
        destinations = {
            "tif": keys.tif,
            "relative": keys.pngs["relative"],
            "fixed": keys.pngs["fixed"],
            "gray": keys.pngs["gray"],
            "metadata": keys.metadata_json,
            "parquet": keys.parquet,
        }
        for kind, key in destinations.items():
            upload_to_r2(r2, bucket, key, str(files[kind]), CONTENT_TYPES[kind])
            uploaded.append(key)

        insert_metadata_to_d1(
            keys.feature_id,
            request.date,
            metadata,
            "",
            keys.tif,
            keys.pngs,
            source=request.source,
            parquet_path=keys.parquet,
        )
        return UploadResult(False, keys, uploaded)
    except Exception as exc:
        status, error = "failed", str(exc)
        raise
    finally:
        log_job_to_d1(
            job_type=job_type,
            feature_id=keys.feature_id,
            date=request.date,
            status=status,
            duration_ms=int((time.time() - started) * 1000),
            error_message=error,
            fatal=False,
        )
