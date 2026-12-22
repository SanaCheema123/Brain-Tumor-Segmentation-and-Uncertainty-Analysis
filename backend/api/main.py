import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.inference.predictor import BrainTumorPredictor
from backend.preprocessing.pipeline import MODALITIES, get_foreground_bbox, preprocess_arrays


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "baseline" / "best_model.pth"
MC_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "mc_dropout" / "mc_dropout_epoch3_checkpoint.pth"
OUTPUT_DIR = Path(os.getenv("PREDICTION_OUTPUT_DIR", PROJECT_ROOT / "outputs" / "predictions")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(os.getenv("MRI_MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
MAX_VOXELS = int(os.getenv("MRI_MAX_VOXELS", str(128 * 1024 * 1024)))
RESULT_ID_RE = re.compile(r"^[0-9a-f]{12}$")
UNCERTAINTY_ARTIFACTS = ("variance", "entropy", "mutual_information")

app = FastAPI(title="Brain Tumor Segmentation API", description="BraTS MRI segmentation using 3D U-Net and Monte Carlo Dropout uncertainty analysis.", version="1.1.0")
logger = logging.getLogger(__name__)
cors_origins = [origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        if not BASELINE_CHECKPOINT.exists() or not MC_CHECKPOINT.exists():
            raise FileNotFoundError("Required model checkpoint is missing")
        _predictor = BrainTumorPredictor(str(BASELINE_CHECKPOINT), str(MC_CHECKPOINT), device="cpu", patch_size=(96, 96, 96), overlap=0.5)
    return _predictor


@app.get("/")
def home():
    return {"message": "Brain Tumor Segmentation API is running.", "version": app.version}


@app.get("/health")
def health():
    return {"status": "healthy", "device": "cpu", "checkpoints": {"baseline": BASELINE_CHECKPOINT.exists(), "mc_dropout": MC_CHECKPOINT.exists()}}


async def load_nifti(upload: UploadFile):
    filename = (upload.filename or "").lower()
    if not filename.endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Only .nii and .nii.gz files are supported.")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="MRI upload exceeds the configured size limit.")
    if not content:
        raise HTTPException(status_code=400, detail="MRI upload is empty.")
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        image = nib.load(str(temp_path))
        if len(image.shape) != 3:
            raise HTTPException(status_code=400, detail="Each MRI must contain a 3D volume.")
        voxel_count = int(np.prod(image.shape, dtype=np.int64))
        if voxel_count <= 0 or voxel_count > MAX_VOXELS:
            raise HTTPException(status_code=400, detail="MRI dimensions exceed the supported voxel limit.")
        source_data = np.asanyarray(image.dataobj).copy()
        # Keep preprocessing's mutable float32 input separate from the retained
        # source voxels; normalize_modality() operates in place on its input.
        volume = np.asarray(source_data, dtype=np.float32).copy()
        if not np.isfinite(volume).all():
            raise HTTPException(status_code=400, detail="MRI contains non-finite voxel values.")
        return volume, image.affine.copy(), (source_data, image.header.copy())
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="MRI file is invalid or could not be read.") from None
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def save_nifti(array, affine, output_path, dtype=None):
    value = np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)
    nib.save(nib.Nifti1Image(value, affine), str(output_path))


def validate_saved_nifti(path, expected_shape, expected_affine):
    """Reopen a saved artifact and verify its spatial grid before publishing it."""
    saved = nib.load(str(path))
    if tuple(saved.shape) != tuple(expected_shape) or not np.allclose(saved.affine, expected_affine, atol=1e-5):
        raise ValueError("Saved result does not match the original MRI spatial grid.")


def restore_to_original_grid(array, bbox, original_shape, dtype=None):
    """Place a cropped (D,H,W) array into its exact original voxel bounding box."""
    cropped = np.asarray(array)
    if cropped.ndim != 3 or len(bbox) != 3 or len(original_shape) != 3:
        raise ValueError("Expected 3D data, bounding box and original shape.")
    expected = tuple(axis.stop - axis.start for axis in bbox)
    if cropped.shape != expected:
        raise ValueError("Cropped output shape does not match the saved bounding box.")
    restored = np.zeros(tuple(original_shape), dtype=dtype or cropped.dtype)
    restored[bbox] = cropped
    return restored


def _result_dir(result_id):
    if not RESULT_ID_RE.fullmatch(result_id):
        raise HTTPException(status_code=400, detail="Invalid result ID.")
    root = OUTPUT_DIR.resolve()
    directory = (root / result_id).resolve()
    if directory.parent != root:
        raise HTTPException(status_code=404, detail="Result not found.")
    return directory


def _artifact_path(result_id, artifact):
    allowed = {f"{name}.nii.gz" for name in MODALITIES} | {"segmentation.nii.gz"} | {f"{name}.nii.gz" for name in UNCERTAINTY_ARTIFACTS}
    if artifact not in allowed:
        raise HTTPException(status_code=400, detail="Invalid artifact name.")
    directory = _result_dir(result_id)
    metadata = _read_metadata(directory)
    if artifact in {f"{name}.nii.gz" for name in UNCERTAINTY_ARTIFACTS} and metadata.get("model") != "mc_dropout":
        raise HTTPException(status_code=404, detail="Artifact is not available for this result.")
    path = (directory / artifact).resolve()
    if path.parent != directory or not path.is_file():
        raise HTTPException(status_code=404, detail="Result artifact not found.")
    return path


def _read_metadata(directory):
    path = directory / "metadata.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Result not found.")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Result metadata is unavailable.") from None


@app.get("/results/{result_id}")
def result_metadata(result_id: str):
    directory = _result_dir(result_id)
    metadata = _read_metadata(directory)
    artifacts = {name: (directory / f"{name}.nii.gz").is_file() for name in [*MODALITIES, "segmentation", *UNCERTAINTY_ARTIFACTS]}
    if metadata.get("model") != "mc_dropout":
        for name in UNCERTAINTY_ARTIFACTS:
            artifacts[name] = False
    urls = {name: f"/results/{result_id}/files/{name}.nii.gz" for name, available in artifacts.items() if available}
    return {**metadata, "artifacts": artifacts, "urls": urls}


@app.get("/results-history")
def result_history():
    """List completed results without allowing malformed folders to affect the response."""
    entries = []
    try:
        directories = list(OUTPUT_DIR.iterdir())
    except OSError:
        logger.exception("Could not scan prediction output directory")
        return {"results": []}
    for directory in directories:
        if not directory.is_dir() or not RESULT_ID_RE.fullmatch(directory.name):
            continue
        try:
            metadata = _read_metadata(directory)
            if (not isinstance(metadata, dict) or metadata.get("status") != "success"
                    or metadata.get("result_id") != directory.name
                    or metadata.get("model") not in {"baseline", "mc_dropout"}):
                continue
            shape = metadata.get("original_shape")
            if (not isinstance(shape, list) or len(shape) != 3
                    or any(not isinstance(value, int) or value <= 0 for value in shape)):
                continue
            artifacts = {name: (directory / f"{name}.nii.gz").is_file()
                         for name in [*MODALITIES, "segmentation", *UNCERTAINTY_ARTIFACTS]}
            if metadata["model"] != "mc_dropout":
                for name in UNCERTAINTY_ARTIFACTS:
                    artifacts[name] = False
            created_at = metadata.get("created_at")
            if not isinstance(created_at, str) or not created_at:
                created_at = datetime.fromtimestamp(directory.stat().st_mtime, timezone.utc).isoformat()
            entries.append({
                "result_id": directory.name,
                "model": metadata["model"],
                "original_shape": shape,
                "artifacts": artifacts,
                "mc_samples": metadata.get("mc_samples") if metadata["model"] == "mc_dropout" else None,
                "created_at": created_at,
            })
        except (HTTPException, OSError, TypeError, ValueError):
            continue
    entries.sort(key=lambda entry: entry["created_at"], reverse=True)
    return {"results": entries}


@app.get("/results/{result_id}/files/{artifact}")
def result_file(result_id: str, artifact: str):
    path = _artifact_path(result_id, artifact)
    return FileResponse(path, media_type="application/gzip", filename=artifact, headers={"Cache-Control": "no-store, private, max-age=0", "Pragma": "no-cache", "X-Content-Type-Options": "nosniff", "Content-Disposition": f'attachment; filename="{artifact}"'})


@app.post("/predict")
async def predict(t1n: UploadFile = File(...), t1c: UploadFile = File(...), t2w: UploadFile = File(...), t2f: UploadFile = File(...), model: str = Form("baseline"), mc_samples: int = Form(5)):
    if model not in ["baseline", "mc_dropout"]:
        raise HTTPException(status_code=400, detail="Model must be baseline or mc_dropout.")
    if not 2 <= mc_samples <= 20:
        raise HTTPException(status_code=400, detail="mc_samples must be between 2 and 20.")
    result_dir = None
    try:
        uploads = {"t1n": t1n, "t1c": t1c, "t2w": t2w, "t2f": t2f}
        modalities, images = {}, {}
        reference_affine = reference_shape = None
        for name in MODALITIES:
            volume, affine, image = await load_nifti(uploads[name])
            if reference_shape is None:
                reference_shape, reference_affine = volume.shape, affine
            elif volume.shape != reference_shape:
                raise HTTPException(status_code=400, detail="All MRI modalities must have identical shapes.")
            elif not np.allclose(affine, reference_affine, atol=1e-4):
                raise HTTPException(status_code=400, detail="MRI modality spatial affines do not match.")
            modalities[name], images[name] = volume, image
        bbox = get_foreground_bbox([modalities[name] for name in MODALITIES])
        image = preprocess_arrays(modalities)
        if tuple(image.shape[1:]) != tuple(axis.stop - axis.start for axis in bbox):
            raise ValueError("Preprocessed crop does not match foreground bounding box.")
        predictor = get_predictor()
        result_id = uuid4().hex[:12]
        result_dir = OUTPUT_DIR / result_id
        result_dir.mkdir(parents=False, exist_ok=False)
        for name in MODALITIES:
            # Re-save voxel data with the original header and affine in a server-named file.
            source_data, original_header = images[name]
            saved = nib.Nifti1Image(source_data, reference_affine, original_header.copy())
            original_path = result_dir / f"{name}.nii.gz"
            nib.save(saved, str(original_path))
            validate_saved_nifti(original_path, reference_shape, reference_affine)
        prediction = predictor.predict_baseline(image) if model == "baseline" else predictor.predict_mc_dropout(image, mc_samples=mc_samples)
        cropped_segmentation = np.asarray(prediction["segmentation"], dtype=np.uint8)
        segmentation = restore_to_original_grid(cropped_segmentation, bbox, reference_shape, dtype=np.uint8)
        if segmentation.shape != reference_shape:
            raise ValueError("Restored segmentation shape mismatch.")
        save_nifti(segmentation, reference_affine, result_dir / "segmentation.nii.gz", dtype=np.uint8)
        validate_saved_nifti(result_dir / "segmentation.nii.gz", reference_shape, reference_affine)
        # Keep a complete availability map so clients can distinguish an
        # unavailable MC artifact from a malformed/missing response field.
        available = {name: False for name in [*MODALITIES, "segmentation", *UNCERTAINTY_ARTIFACTS]}
        for name in [*MODALITIES, "segmentation"]:
            available[name] = True
        if model == "mc_dropout":
            for name in UNCERTAINTY_ARTIFACTS:
                uncertainty = restore_to_original_grid(prediction[name], bbox, reference_shape, dtype=np.float32)
                if uncertainty.shape != reference_shape:
                    raise ValueError("Restored uncertainty map shape mismatch.")
                save_nifti(uncertainty, reference_affine, result_dir / f"{name}.nii.gz", dtype=np.float32)
                validate_saved_nifti(result_dir / f"{name}.nii.gz", reference_shape, reference_affine)
                available[name] = True
        metadata = {"status": "success", "result_id": result_id, "model": model, "original_shape": list(reference_shape), "segmentation_shape": list(segmentation.shape), "crop_bbox": [[axis.start, axis.stop] for axis in bbox], "tumor_labels": [int(x) for x in np.unique(segmentation)], "artifact_availability": available}
        if model == "mc_dropout":
            metadata["mc_samples"] = mc_samples
        with (result_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle)
        artifact_urls = {name: f"/results/{result_id}/files/{name}.nii.gz" for name, present in available.items() if present}
        response = {**metadata, "modalities": list(MODALITIES), "artifacts": available, "urls": artifact_urls, "segmentation": artifact_urls["segmentation"]}
        if model == "mc_dropout":
            response["uncertainty_maps"] = {name: artifact_urls[name] for name in UNCERTAINTY_ARTIFACTS}
        return response
    except HTTPException:
        if result_dir and result_dir.exists():
            import shutil
            shutil.rmtree(result_dir, ignore_errors=True)
        raise
    except Exception:
        logger.exception("Prediction failed (model=%s, mc_samples=%d)", model, mc_samples)
        if result_dir and result_dir.exists():
            import shutil
            shutil.rmtree(result_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Prediction could not be completed.") from None
