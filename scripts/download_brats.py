
import os
from pathlib import Path
import synapseclient

# Configuration
DATASET_ID = "syn51514132"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "raw" / "brats_gli"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Check token
token = os.environ.get("SYNAPSE_TOKEN")

if not token:
    raise RuntimeError("SYNAPSE_TOKEN environment variable not found!")

# Connect to Synapse
syn = synapseclient.Synapse()
syn.login(authToken=token)

print("Synapse login successful!")
print("Starting BraTS GLI training dataset download...")

# Download dataset
downloaded_file = syn.get(
    DATASET_ID,
    downloadLocation=str(DOWNLOAD_DIR)
)

print("\nDownload completed successfully!")
print("Downloaded file:", downloaded_file.path)
print("Saved location:", DOWNLOAD_DIR)
print("File size (GB):", round(
    Path(downloaded_file.path).stat().st_size / (1024**3), 2
))
