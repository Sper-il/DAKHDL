
from pathlib import Path
from huggingface_hub import snapshot_download
import zipfile
import shutil

# ==============================
# CONFIGURATION
# ==============================

REPO_ID = "luel/emofi-mead"

# Thay đổi đường dẫn nếu muốn lưu ở ổ D hoặc E
DOWNLOAD_DIR = Path(r"E:\DAKHDL\data")

# ==============================
# STEP 1: DOWNLOAD
# ==============================

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

print("Starting dataset download...")
print("Total size: approximately 22.4 GB")

snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=str(DOWNLOAD_DIR)
)

print("\nDownload completed!")

# ==============================
# STEP 2: EXTRACT ZIP FILES
# ==============================

extract_tasks = {
    "MEAD_features.zip": "MEAD",
    "MEAD_test_wavs.zip": "MEAD_processed",
    "MEAD_corpus.zip": "MEAD_corpus"
}

for zip_name, folder_name in extract_tasks.items():

    zip_path = DOWNLOAD_DIR / zip_name
    output_dir = DOWNLOAD_DIR / "data" / folder_name

    if not zip_path.exists():
        print(f"Missing file: {zip_name}")
        continue

    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"Already extracted: {folder_name}")
        continue

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nExtracting {zip_name}...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    print(f"Completed: {output_dir}")

print("\nALL TASKS COMPLETED!")
print(f"Dataset location: {DOWNLOAD_DIR}")
