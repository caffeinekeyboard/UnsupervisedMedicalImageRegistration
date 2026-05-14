"""Download the downsampled LSFM dataset from Google Drive.

The full data/ tree is gitignored and too large to ship with the repo. This
script pulls only the 8x-downsampled stains + segmentation + the small
Nuclei.jpg reference, which is everything you need to run the exploration
and registration code at interactive speed.

Usage (after cloning):
    pip install gdown
    python utils/download_data.py

To re-download a single item or force re-extraction, delete the target
directory under data/sub_I45/brocas_area/ and re-run.

To set this up as the maintainer:
    1. Zip each *_downsampled directory at data/sub_I45/brocas_area/.
    2. Upload the four zips and Nuclei.jpg to a Google Drive folder.
    3. For each file: right-click -> Share -> "Anyone with the link" -> Viewer.
    4. The share link looks like
           https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing
       Copy <FILE_ID> into the FILE_IDS dict below.
    5. Commit this file with the IDs filled in.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# --- Fill these in after uploading to Google Drive ---------------------------
# Each value is the file ID from the share link (the part between /d/ and /view).
FILE_IDS: dict[str, str] = {
    "NeuN_downsampled.zip": "1R-deNYZ6hRQvNce3FLypBtiBmHIEN7x5",
    "Calretinin_downsampled.zip": "12CAuYtQIO9OkGNhJxMHgxKQ1BYcj3oCC",
    "Somatostatin_downsampled.zip": "1kJ3Qc18r1vi2cz1hXf2GpEI2pzfK3lHO",
    "segmentation_prediction_downsampled.zip": "1GCN9cyOE8w__sglpLPwQibM8Y4hAyi0k",
    "Nuclei.jpg": "18izLAU8sYnh4uljfTPwFTZ_Nxj8m93LN",
}
# -----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = REPO_ROOT / "data" / "sub_I45" / "brocas_area"


def have_gdown() -> bool:
    try:
        import gdown  # noqa: F401
        return True
    except ImportError:
        return False


def gdown_download(file_id: str, out_path: Path) -> None:
    url = f"https://drive.google.com/uc?id={file_id}"
    subprocess.run(
        [sys.executable, "-m", "gdown", url, "-O", str(out_path)],
        check=True,
    )


def already_present(name: str) -> bool:
    if name.endswith(".zip"):
        return (DEST_DIR / name[:-4]).is_dir()
    return (DEST_DIR / name).exists()


def fetch(name: str, file_id: str) -> None:
    if file_id == "REPLACE_WITH_FILE_ID" or not file_id:
        print(f"[skip] {name}: no file ID configured")
        return
    if already_present(name):
        print(f"[skip] {name}: already present")
        return

    target = DEST_DIR / name
    print(f"[get ] {name} -> {target}")
    gdown_download(file_id, target)

    if name.endswith(".zip"):
        print(f"[unzip] {name}")
        with zipfile.ZipFile(target) as zf:
            zf.extractall(DEST_DIR)
        target.unlink()


def main() -> None:
    if not have_gdown():
        sys.exit("gdown is not installed. Run: pip install gdown")

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILE_IDS.items():
        fetch(name, file_id)
    print(f"\nDone. Data in {DEST_DIR}")


if __name__ == "__main__":
    main()