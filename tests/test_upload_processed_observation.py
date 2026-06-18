import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lambda_functions"))

from upload_processed_observation import (
    ExistingObservationError,
    MetadataValidationError,
    UploadRequest,
    build_object_keys,
    upload_processed_observation,
    validate_input,
)

META = {
    "min_temp": 294.1,
    "max_temp": 302.4,
    "mean_temp": 298.2,
    "median_temp": 298.0,
    "std_dev": 1.4,
    "data_points": 12345,
    "water_pixel_count": 12345,
    "land_pixel_count": 500,
    "filter_stats": {"total": 12845},
    "pixel_size": 0.00027,
    "pixel_size_x": 0.00028,
    "source_crs": "EPSG:32651",
    "transform": {"a": 30, "b": 0, "c": 123456, "d": 0, "e": -30, "f": 987654},
}


def write_input(root: Path, metadata=META) -> Path:
    root.mkdir()
    for name in ("filter.tif", "relative.png", "fixed.png", "gray.png", "data.parquet"):
        (root / name).write_bytes(name.encode())
    (root / "metadata.json").write_text(json.dumps(metadata))
    return root


def req(input_dir: Path, **overrides) -> UploadRequest:
    return UploadRequest(
        source=overrides.pop("source", "landsat"),
        name=overrides.pop("name", "Magat"),
        location=overrides.pop("location", "lake"),
        date=overrides.pop("date", "2024-12-27T10:23:45"),
        input_dir=input_dir,
        **overrides,
    )


def test_build_object_keys_matches_frontend_storage_contract():
    keys = build_object_keys(source="landsat", name="Magat", location="lake", date="2024-12-27T10:23:45")
    assert keys.feature_id == "Magat"
    assert keys.tif == "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter.tif"
    assert keys.pngs["relative"] == "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_relative.png"
    assert keys.metadata_json == "LANDSAT/Magat/lake/metadata/Magat_lake_2024-12-27_filter_metadata.json"
    assert keys.parquet == "LANDSAT/Magat/lake/Magat_lake_2024.parquet"


def test_build_object_keys_keeps_non_lake_location_in_feature_id():
    keys = build_object_keys(source="ecostress", name="Songkhla", location="reservoir", date="2026-03-15")
    assert keys.feature_id == "Songkhla/reservoir"
    assert keys.parquet == "ECO/Songkhla/reservoir/Songkhla_reservoir_2026.parquet"


def test_validate_input_rejects_missing_required_metadata(tmp_path):
    bad = {**META, "transform": {**META["transform"]}}
    del bad["transform"]["f"]
    with pytest.raises(MetadataValidationError, match="transform.f"):
        validate_input(req(write_input(tmp_path / "processed", bad)))


def test_dry_run_does_not_upload_or_write_d1(tmp_path, monkeypatch):
    calls = []
    for name in ("get_r2_backend", "upload_to_r2", "insert_metadata_to_d1", "log_job_to_d1"):
        monkeypatch.setattr(f"upload_processed_observation.{name}", lambda *a, **k: calls.append(name))

    result = upload_processed_observation(req(write_input(tmp_path / "processed"), dry_run=True))

    assert result.dry_run is True
    assert result.keys.parquet == "LANDSAT/Magat/lake/Magat_lake_2024.parquet"
    assert calls == []


def test_upload_refuses_existing_observation_without_force(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "upload_processed_observation.query_d1",
        lambda *a, **k: {"result": [{"results": [{"date": "2024-12-27T10:23:45"}]}]},
    )

    with pytest.raises(ExistingObservationError, match="already exists"):
        upload_processed_observation(req(write_input(tmp_path / "processed"), dry_run=False))


def test_upload_writes_expected_r2_objects_and_d1_metadata(tmp_path, monkeypatch):
    uploaded, inserted, jobs = [], [], []
    monkeypatch.setenv("R2_BUCKET_NAME", "multitifs")
    monkeypatch.setattr("upload_processed_observation.query_d1", lambda *a, **k: {"result": [{"results": []}]})
    monkeypatch.setattr("upload_processed_observation.get_r2_backend", lambda: object())
    monkeypatch.setattr(
        "upload_processed_observation.upload_to_r2",
        lambda r2, bucket, key, path, content_type=None: uploaded.append((bucket, key, Path(path).name, content_type)),
    )
    monkeypatch.setattr("upload_processed_observation.insert_metadata_to_d1", lambda *a, **k: inserted.append((a, k)))
    monkeypatch.setattr("upload_processed_observation.log_job_to_d1", lambda *a, **k: jobs.append((a, k)))

    result = upload_processed_observation(req(write_input(tmp_path / "processed"), dry_run=False))

    assert result.uploaded_keys[-1] == "LANDSAT/Magat/lake/Magat_lake_2024.parquet"
    assert uploaded == [
        ("multitifs", "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter.tif", "filter.tif", "image/tiff"),
        ("multitifs", "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_relative.png", "relative.png", "image/png"),
        ("multitifs", "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_fixed.png", "fixed.png", "image/png"),
        ("multitifs", "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_gray.png", "gray.png", "image/png"),
        ("multitifs", "LANDSAT/Magat/lake/metadata/Magat_lake_2024-12-27_filter_metadata.json", "metadata.json", "application/json"),
        ("multitifs", "LANDSAT/Magat/lake/Magat_lake_2024.parquet", "data.parquet", "application/octet-stream"),
    ]
    assert inserted == [(
        (
            "Magat",
            "2024-12-27T10:23:45",
            META,
            "",
            "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter.tif",
            {
                "relative": "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_relative.png",
                "fixed": "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_fixed.png",
                "gray": "LANDSAT/Magat/lake/Magat_lake_2024-12-27_filter_gray.png",
            },
        ),
        {"source": "landsat", "parquet_path": "LANDSAT/Magat/lake/Magat_lake_2024.parquet"},
    )]
    assert jobs[0][1]["job_type"] == "landsat_upload"
    assert jobs[-1][1]["status"] == "success"
