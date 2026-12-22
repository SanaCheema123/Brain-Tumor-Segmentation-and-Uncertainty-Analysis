

https://github.com/user-attachments/assets/0f01bcc0-2ff2-4621-ad99-86d7dd801cff

# Brain Tumor Segmentation Using 3D U-Net and Monte Carlo Dropout Uncertainty Analysis

## Project Overview

This project is a research application for four-modality brain MRI segmentation. A FastAPI backend accepts co-registered NIfTI volumes, applies a 3D U-Net checkpoint, and saves a segmentation in the input spatial grid. Users can select either the baseline checkpoint or a Monte Carlo (MC) Dropout checkpoint. MC Dropout inference also saves voxel-wise uncertainty maps. A React and TypeScript frontend submits studies and displays saved MRI, segmentation, and available uncertainty maps.

The repository contains checkpoints and application code. The root `requirements.txt` and `configs/config.yaml` are currently empty; the Python dependencies therefore have to be installed explicitly (see setup). Training and evaluation scripts are present but empty, so this repository does not provide an executable training pipeline or stored evaluation results.

## Problem Statement

Manual delineation of glioma regions in MRI is time-consuming, and a segmentation alone does not show where a model's predictions vary. This project provides a multi-modal 3D segmentation workflow and, for the MC Dropout model, complementary uncertainty maps that can be reviewed alongside the predicted labels.

## Project Objectives

- Process four MRI modalities as a single volumetric input.
- Run baseline or MC Dropout 3D U-Net inference using the supplied checkpoints.
- Preserve the source MRI grid when writing prediction artifacts.
- Present MRI slices, segmentation labels, and MC uncertainty maps in a browser viewer.
- Persist completed results locally so they can be listed and reopened.
- Provide metric calculation utilities without presenting unmeasured performance results.

## Key Features

- NIfTI (`.nii` and `.nii.gz`) upload for all four required modalities.
- Input validation for 3D volumes, finite voxel values, equal dimensions, and matching affines.
- Nonzero-voxel z-score normalization and a shared foreground crop for inference.
- Sliding-window 3D inference with overlapping patches.
- Baseline segmentation or MC Dropout segmentation with 2–20 stochastic passes.
- Saved source modalities, segmentation, metadata, and (for MC Dropout) variance, entropy, and mutual-information volumes.
- Result history backed by the local output directory.
- Browser viewer with three anatomical orientations, overlays, slice selection, window/level, opacity, zoom, and pan.

## Technologies and Frameworks Used

- **Backend:** Python, FastAPI, Uvicorn, PyTorch, NumPy, NiBabel.
- **Frontend:** React 18, TypeScript, Vite, React Router, `nifti-reader-js`, and `lucide-react`.
- **Tests in the repository:** pytest and FastAPI `TestClient` on the backend; Vitest on the frontend.
- **Dataset download utility:** Synapse Python client (`synapseclient`).

`requirements.txt` is empty, so it does not declare or pin Python packages. `frontend/package.json` and `frontend/package-lock.json` define the JavaScript dependencies.

## System Architecture

```text
Browser (React + TypeScript)
  ├─ Uploads four NIfTI volumes and model options ──> FastAPI `/predict`
  ├─ Requests result metadata/history/artifacts <──── FastAPI result routes
  └─ Parses NIfTI and renders MRI, label, and uncertainty canvases

FastAPI
  ├─ Validates volumes, normalizes and crops foreground
  ├─ Loads baseline and MC Dropout 3D U-Net checkpoints
  ├─ Runs overlapping sliding-window inference
  └─ Restores outputs to the original grid and stores them under outputs/predictions
```

The API initializes its predictor lazily and is configured to use CPU. Both checkpoints must exist at the paths described below before prediction can start. The default CORS origins are `http://127.0.0.1:5173` and `http://localhost:5173`.

## Project Workflow

1. Select one NIfTI volume for each MRI modality from the same study.
2. The API validates the files and checks that all modalities have the same shape and affine.
3. It z-score normalizes nonzero voxels per modality, determines the common nonzero foreground bounding box, and crops the stacked four-channel input.
4. The predictor applies overlapping 3D patches (96 × 96 × 96 in the API configuration), averages probabilities in overlapping regions, and selects the highest-probability class per voxel.
5. For MC Dropout, dropout layers remain active during repeated inference passes; the other model layers stay in evaluation mode.
6. The API restores the segmentation and uncertainty volumes into the original input shape and saves NIfTI artifacts with the reference affine. The cropped-away area is zero-filled.
7. The frontend retrieves the result and displays its source MRI and overlays. Saved results can be reopened from Analysis Results.

## Dataset Information

The project is intended for the **BraTS 2023 GLI** (Glioma) dataset. The repository includes a Synapse download script targeting the challenge training-data entity. Downloading requires the user to provide their own Synapse credentials via the `SYNAPSE_TOKEN` environment variable; no credential is included here. Dataset access and terms are governed by the dataset provider.

The inference API requires four co-registered 3D modalities:

| API field | Modality |
| --- | --- |
| `t1n` | T1 Native |
| `t1c` | T1 Contrast (T1 post-contrast) |
| `t2w` | T2 Weighted |
| `t2f` | T2 FLAIR |

The segmentation class convention documented in the project metrics and viewer is:

| Label | Meaning |
| --- | --- |
| `0` | Background |
| `1` | NCR/NET: necrotic and non-enhancing tumor region |
| `2` | Edema |
| `3` | Enhancing tumor |

These are the label IDs used by this implementation; outputs are not converted to a different label convention.

## Deep Learning Models

### 3D U-Net baseline model

`backend/models/unet.py` implements `Small3DUNet`. It accepts a tensor shaped `(batch, 4, D, H, W)` and produces four class logits per voxel. Its encoder and decoder use 3D convolution blocks (two 3 × 3 × 3 convolutions, instance normalization, and ReLU), max pooling, transposed-convolution upsampling, and skip connections. The output layer is a 1 × 1 × 1 convolution. Baseline inference applies softmax to logits and uses `argmax` over the four classes.

### Monte Carlo Dropout model

The MC variant uses the same U-Net structure with `Dropout3d(p=0.2)` after convolution blocks. At inference, the model is put in evaluation mode and only its dropout layers are re-enabled. Repeated probability predictions are averaged for the segmentation. The API accepts 2 to 20 samples (`mc_samples`, default 5); the frontend starts at 20.

This implementation uses stochastic forward passes as an approximate measure of predictive uncertainty. It does not, by itself, establish clinical confidence or calibration.

## Uncertainty Maps

The MC model produces one scalar volume per voxel for each of these measures:

- **Predictive variance (`variance`):** class-wise variance across MC probability samples, averaged over classes.
- **Predictive entropy (`entropy`):** entropy of the mean class-probability distribution across samples. Larger values indicate a less concentrated mean distribution.
- **Mutual information (`mutual_information`):** predictive entropy minus the mean entropy of individual samples, clipped below at zero. It represents the disagreement component associated with stochastic model predictions.

These maps are available only for MC Dropout results. The viewer offers a heatmap and opacity control; its display scaling is for visualization and does not alter the saved map values.

## Frontend MRI Viewer

The viewer loads saved NIfTI artifacts and supports axial, coronal, and sagittal slices. It provides selection among T1 Native, T1 Contrast, T2 Weighted, and T2 FLAIR; a colored segmentation overlay; and selectable uncertainty overlays when saved maps are available. Slice navigation is via a range control. Window level, window width, segmentation opacity, uncertainty opacity, zoom (mouse wheel), and pan (drag) are adjustable. Overlay volumes are checked against the MRI dimensions and affine before display. The current browser parser requires axis-aligned spatial axes.

## Analysis Results History

Completed analyses are stored in `outputs/predictions/<12-character-result-id>/`. The `/results-history` endpoint lists valid successful result metadata and available artifacts; the frontend's Analysis Results page can reopen those records. This is a local filesystem history, not a user account or remote database. Removing or moving the output directory removes access to its saved analyses.

## Backend API Endpoints

The API is defined in `backend/api/main.py` and is served by default at `http://127.0.0.1:8000`.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | API running message and version. |
| `GET` | `/health` | Health status and checkpoint-file presence. |
| `POST` | `/predict` | Multipart prediction request. Requires `t1n`, `t1c`, `t2w`, and `t2f` files; optional form fields are `model` (`baseline` or `mc_dropout`, default `baseline`) and `mc_samples` (2–20, default 5). |
| `GET` | `/results-history` | List valid completed result entries. |
| `GET` | `/results/{result_id}` | Metadata and artifact availability/URLs for one result. |
| `GET` | `/results/{result_id}/files/{artifact}` | Download a validated saved modality, segmentation, or available uncertainty NIfTI file. |

Prediction artifacts use the names `t1n.nii.gz`, `t1c.nii.gz`, `t2w.nii.gz`, `t2f.nii.gz`, and `segmentation.nii.gz`; MC results also include `variance.nii.gz`, `entropy.nii.gz`, and `mutual_information.nii.gz`. The default maximum upload size is 512 MiB per uploaded volume. Limits can be configured with `MRI_MAX_UPLOAD_BYTES` and `MRI_MAX_VOXELS`; the output directory can be changed with `PREDICTION_OUTPUT_DIR`.

## Project Folder Structure

```text
.
├── backend/
│   ├── api/main.py                 # FastAPI routes and result persistence
│   ├── evaluation/metrics.py       # Dice, IoU, precision, recall utilities
│   ├── inference/predictor.py      # Checkpoint loading and sliding-window inference
│   ├── models/unet.py              # Baseline and dropout U-Net
│   ├── preprocessing/pipeline.py   # Normalization and foreground crop
│   └── uncertainty/mc_dropout.py   # Uncertainty helper calculations
├── checkpoints/
│   ├── baseline/best_model.pth
│   └── mc_dropout/mc_dropout_epoch3_checkpoint.pth
├── configs/config.yaml             # Currently empty
├── data/                           # Dataset/download and processing locations
├── docs/                           # Project documentation assets, if present
├── frontend/
│   ├── src/App.tsx                 # Application screens and upload flow
│   ├── src/components/viewer/      # MRI viewer and overlays
│   ├── src/services/               # API and NIfTI handling
│   ├── package.json
│   └── tests/                      # Frontend tests
├── notebooks/                      # Dataset exploration notebook
├── outputs/predictions/            # Local result artifacts
├── reports/                        # Reports, if present
├── scripts/                        # Dataset downloader; other script files are empty
├── tests/                          # Backend test files
├── requirements.txt                # Currently empty
└── README.md
```

## System Requirements

- Windows 11 with PowerShell.
- Python installed and available as `py` (or use `python` in the commands below).
- Node.js and npm installed and available on `PATH`.
- Disk space for the Python environment, MRI files, model checkpoints, and result artifacts.
- CPU is supported by the API configuration. Inference can take several minutes on CPU, as indicated in the frontend. No tested minimum RAM, GPU, Python, or Node version is specified in the repository.

## Installation Guide for Windows 11

Open PowerShell in the project root. Because the root dependency file is empty, install the imports used by the backend explicitly. These commands do not pin versions:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy nibabel fastapi "uvicorn[standard]" python-multipart torch pytest httpx synapseclient
```

If PowerShell blocks activation, use the environment interpreter directly with the correctly rooted path `.\.venv\Scripts\python.exe`.

Install frontend packages from the committed lockfile:

```powershell
Set-Location .\frontend
npm ci
Set-Location ..
```

The prediction API expects both checkpoint files to exist at the paths listed in the structure. The repository currently contains these checkpoint files. No training command is supplied by the empty `scripts/train_unet.py`.

## Backend Setup and Execution Commands

From the project root, with the Python environment active:

```powershell
python -m uvicorn backend.api.main:app --reload --host 127.0.0.1 --port 8000
```

The API is documented by FastAPI at `http://127.0.0.1:8000/docs`. Check `http://127.0.0.1:8000/health` for service status and checkpoint presence. Prediction loads checkpoints lazily when the first request is made.

Optional environment settings can be set in the current PowerShell session, for example:

```powershell
$env:CORS_ALLOW_ORIGINS = "http://127.0.0.1:5173,http://localhost:5173"
$env:PREDICTION_OUTPUT_DIR = ".\outputs\predictions"
```

## Frontend Setup and Execution Commands

In a second PowerShell window, from the project root:

```powershell
Set-Location .\frontend
npm run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). The frontend uses `http://127.0.0.1:8000` by default. To point it at another API address, create `frontend/.env.local` with a line such as:

```text
VITE_API_URL=http://127.0.0.1:8000
```

Restart the Vite server after changing the environment file. The repository's `.env.example` is empty.

## How to Use the Application

1. Start the backend and frontend in separate PowerShell windows.
2. Open the Vite URL and navigate to **New Analysis**.
3. Add one `.nii` or `.nii.gz` file for each of T1 Native, T1 Contrast, T2 Weighted, and T2 FLAIR. The files must be 3D and have matching dimensions and affine transforms.
4. Choose **Baseline 3D U-Net** or **MC Dropout**. For MC Dropout, choose between 2 and 20 samples.
5. Start analysis and wait for the API response. A successful result is saved under `outputs/predictions`.
6. On **Analysis Results**, open the saved result, select a modality and orientation, and adjust the slice and display controls. Enable the segmentation overlay and, for MC results, select an uncertainty map.

## Testing and Verification

Backend tests are under `tests/`; frontend tests are under `frontend/tests/` and alongside the frontend service. The active backend tests cover MC inference and API result handling (`tests/test_predictor_mc_dropout.py` and `tests/test_api_results.py`). `tests/test_preprocessing.py`, `tests/test_models.py`, and `tests/test_metrics.py` are empty placeholder files. The frontend has tests for NIfTI parsing/slice utilities and result API helpers (`frontend/tests/niftiService.test.ts` and `frontend/src/services/resultsApi.test.ts`). The root `test_synapse.py` is a credential-gated Synapse login script, not a pytest test module; it raises an error during collection when `SYNAPSE_TOKEN` is unset.

Run the existing suites with:

```powershell
python -m pytest .\tests
Set-Location .\frontend
npm test
```

The backend command requires the backend/test dependencies listed in the setup section. In this review environment, the backend command could not run because `pytest` was not installed in the active Python interpreter. The frontend `npm test` command could not load `vite.config.ts` because the environment denied access while resolving the config path. These are environment execution failures, not passing test results. The metric functions in `backend/evaluation/metrics.py` calculate class-wise Dice, IoU, precision, and recall plus mean foreground Dice and accuracy; the frontend currently displays an empty evaluation state and does not show measured scores.

## Limitations

- The root Python requirements file and YAML configuration are empty; installed package versions are not pinned there.
- The included training, dataset preparation, and evaluation script files are empty; checkpoint creation and end-to-end model evaluation are not reproducible from those scripts.
- Predictions require the supplied checkpoint files and use CPU in the API's predictor construction.
- The API requires four matching, co-registered 3D inputs and processes one study per request.
- The frontend NIfTI viewer currently rejects oblique axes.
- Results are stored on the local filesystem without user management, database indexing, or automatic retention policy.
- No benchmark results, clinical validation, or uncertainty calibration results are supplied by the implementation.

## Future Enhancements

Potential next steps, not currently implemented, include adding a pinned Python dependency manifest, completing and documenting dataset preparation/training/evaluation pipelines, adding reproducible evaluation reports, supporting additional spatial orientations in the viewer, and adding configurable result retention and deployment guidance.

## Academic Disclaimer

This project is an academic and research software implementation. Its outputs are not a medical diagnosis and must not be used as the sole basis for clinical decisions. Segmentation and uncertainty maps require review by qualified professionals and validation for the intended research setting.







