import tempfile
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import main


class StubPredictor:
    def predict_baseline(self, image):
        labels = np.ones(image.shape[1:], dtype=np.uint8)
        return {"segmentation": labels}

    def predict_mc_dropout(self, image, mc_samples):
        return {
            "segmentation": np.full(image.shape[1:], 2, dtype=np.uint8),
            "variance": np.full(image.shape[1:], 0.25, dtype=np.float32),
            "entropy": np.full(image.shape[1:], 0.5, dtype=np.float32),
            "mutual_information": np.full(image.shape[1:], 0.1, dtype=np.float32),
        }


class FailingPredictor(StubPredictor):
    def predict_baseline(self, image):
        raise RuntimeError("internal inference detail")


def nifti_bytes(array, affine):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "volume.nii.gz"
        nib.save(nib.Nifti1Image(array, affine), str(path))
        return path.read_bytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "_predictor", StubPredictor())
    return TestClient(main.app)


def upload_files():
    affine = np.array([[1.2, 0, 0, 12], [0, 1.3, 0, -8], [0, 0, 1.4, 4], [0, 0, 0, 1]], dtype=float)
    volume = np.zeros((8, 9, 10), dtype=np.float32)
    volume[2:6, 3:8, 1:9] = np.arange(4 * 5 * 8, dtype=np.float32).reshape(4, 5, 8) + 1
    return {
        name: (f"scan-{name}.nii.gz", nifti_bytes(volume, affine), "application/octet-stream")
        for name in main.MODALITIES
    }, volume, affine


@pytest.mark.parametrize("model", ["baseline", "mc_dropout"])
def test_prediction_preserves_original_and_restores_outputs(client, model):
    files, volume, affine = upload_files()
    response = client.post("/predict", files=files, data={"model": model, "mc_samples": "3"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["original_shape"] == list(volume.shape)
    assert result["segmentation_shape"] == list(volume.shape)
    assert result["crop_bbox"] == [[2, 6], [3, 8], [1, 9]]
    assert set(result["modalities"]) == set(main.MODALITIES)
    directory = main.OUTPUT_DIR / result["result_id"]
    for modality in main.MODALITIES:
        saved = nib.load(str(directory / f"{modality}.nii.gz"))
        np.testing.assert_array_equal(saved.get_fdata(), volume)
        np.testing.assert_allclose(saved.affine, affine)
    segmentation = nib.load(str(directory / "segmentation.nii.gz"))
    assert segmentation.shape == volume.shape
    assert segmentation.get_data_dtype() == np.dtype("uint8")
    np.testing.assert_allclose(segmentation.affine, affine)
    labels = segmentation.get_fdata()
    assert np.all(labels[2:6, 3:8, 1:9] == (1 if model == "baseline" else 2))
    assert np.count_nonzero(labels[:2]) == 0
    metadata = client.get(f"/results/{result['result_id']}")
    assert metadata.status_code == 200
    assert metadata.json()["original_shape"] == list(volume.shape)
    assert client.get(result["urls"]["segmentation"]).status_code == 200
    if model == "baseline":
        assert not any(result["artifacts"][name] for name in main.UNCERTAINTY_ARTIFACTS)
        assert client.get(f"/results/{result['result_id']}/files/entropy.nii.gz").status_code == 404
    else:
        for name in main.UNCERTAINTY_ARTIFACTS:
            image = nib.load(str(directory / f"{name}.nii.gz"))
            assert image.shape == volume.shape
            assert image.get_data_dtype() == np.dtype("float32")
            np.testing.assert_allclose(image.affine, affine)
            assert client.get(result["urls"][name]).status_code == 200


def test_rejects_invalid_ids_and_artifact_paths(client):
    assert client.get("/results/../../etc").status_code in (400, 404)
    assert client.get("/results/000000000000/files/..%2F..%2Fsecret").status_code in (400, 404)
    assert client.get("/results/000000000000/files/secret.nii.gz").status_code == 400


def test_rejects_bad_nifti_content_without_debug_details(client):
    files = {name: (f"{name}.nii", b"not a NIfTI", "application/octet-stream") for name in main.MODALITIES}
    response = client.post("/predict", files=files, data={"model": "baseline"})
    assert response.status_code == 400
    assert "Traceback" not in response.text and "Could not read" not in response.text


def test_result_file_missing_returns_404(client):
    assert client.get("/results/aaaaaaaaaaaa").status_code == 404


def test_history_lists_only_successful_results_and_uses_mtime_fallback(client, tmp_path):
    valid = {
        "228ddaff150b": {"status": "success", "result_id": "228ddaff150b", "model": "mc_dropout", "original_shape": [8, 9, 10], "mc_samples": 20},
        "4fe62b7b13bb": {"status": "success", "result_id": "4fe62b7b13bb", "model": "baseline", "original_shape": [8, 9, 10]},
    }
    for result_id, metadata in valid.items():
        directory = tmp_path / result_id
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (directory / "segmentation.nii.gz").write_bytes(b"saved")
    (tmp_path / "4188e4dbc8b9").mkdir()
    invalid = tmp_path / "7955e289b103"
    invalid.mkdir()
    (invalid / "metadata.json").write_text("{broken", encoding="utf-8")
    newest = tmp_path / "228ddaff150b"
    os.utime(newest, (2000000000, 2000000000))
    older = tmp_path / "4fe62b7b13bb"
    os.utime(older, (1900000000, 1900000000))

    response = client.get("/results-history")
    assert response.status_code == 200
    results = response.json()["results"]
    assert [entry["result_id"] for entry in results] == ["228ddaff150b", "4fe62b7b13bb"]
    assert results[0]["created_at"].startswith("2033-05-18")
    assert results[0]["mc_samples"] == 20
    assert results[0]["artifacts"]["segmentation"] is True
    assert results[0]["artifacts"]["entropy"] is False


def test_history_reopens_saved_result_through_validated_artifact_route(client, tmp_path):
    result_id = "7385dd3b51c8"
    directory = tmp_path / result_id
    directory.mkdir()
    metadata = {"status": "success", "result_id": result_id, "model": "baseline", "original_shape": [2, 2, 2]}
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "t1n.nii.gz").write_bytes(b"saved MRI")
    (directory / "segmentation.nii.gz").write_bytes(b"saved segmentation")

    entry = client.get("/results-history").json()["results"][0]
    details = client.get(f"/results/{entry['result_id']}")
    assert details.status_code == 200
    assert details.json()["urls"]["t1n"] == f"/results/{result_id}/files/t1n.nii.gz"
    assert client.get(details.json()["urls"]["segmentation"]).content == b"saved segmentation"
    assert client.get(f"/results/{result_id}/files/entropy.nii.gz").status_code == 404


def test_unexpected_prediction_error_is_logged_but_response_is_generic(client, monkeypatch, caplog):
    monkeypatch.setattr(main, "_predictor", FailingPredictor())
    files, _, _ = upload_files()

    with caplog.at_level("ERROR", logger=main.__name__):
        response = client.post("/predict", files=files, data={"model": "baseline"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction could not be completed."}
    assert "internal inference detail" not in response.text
    assert "Prediction failed (model=baseline" in caplog.text
    assert "Traceback" in caplog.text
