"""Set up the Olivetti faces dataset when fetch_olivetti_faces() fails with HTTP 403.

figshare blocks the download from Python, but it works in a browser. This script takes the
file downloaded in the browser and does what fetch_olivetti_faces() would have done:

1. Checks that the file is the right one (same SHA-256 checksum as scikit-learn uses).
2. Saves it in the scikit-learn cache, so fetch_olivetti_faces() works afterwards (also for PCA).
3. Saves the first face as samples/face_0_gray.jpg, used in the LBP part.

Usage (from the repo folder, with .venv active):
    1. Open https://ndownloader.figshare.com/files/5976027 in the browser.
       This downloads olivettifaces.mat (about 1.5 MB).
    2. python src/setup_olivetti.py                     (looks in ~/Downloads)
       python src/setup_olivetti.py path/to/olivettifaces.mat
"""

import hashlib
import sys
from pathlib import Path

import joblib
from scipy.io import loadmat
from skimage import io, img_as_ubyte
from sklearn.datasets import fetch_olivetti_faces, get_data_home

# The checksum scikit-learn uses for this file (sklearn/datasets/_olivetti_faces.py)
CHECKSUM = "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794"

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = REPO_ROOT / "samples" / "face_0_gray.jpg"


def find_mat_file():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser()
    candidates = [
        Path.home() / "Downloads" / "olivettifaces.mat",
        REPO_ROOT.parent / "olivettifaces.mat",
        REPO_ROOT / "olivettifaces.mat",
    ]
    for path in candidates:
        if path.exists():
            return path
    sys.exit(
        "Could not find olivettifaces.mat. Download it in the browser from\n"
        "  https://ndownloader.figshare.com/files/5976027\n"
        "or give the path: python src/setup_olivetti.py path/to/olivettifaces.mat"
    )


def main():
    mat_path = find_mat_file()
    print("Using:", mat_path)

    sha256 = hashlib.sha256(mat_path.read_bytes()).hexdigest()
    if sha256 != CHECKSUM:
        sys.exit(f"Wrong file: checksum {sha256} does not match the Olivetti file.")

    # Same steps as fetch_olivetti_faces() after a download
    data_home = Path(get_data_home())
    data_home.mkdir(parents=True, exist_ok=True)
    cache_path = data_home / "olivetti_py3.pkz"
    faces = loadmat(file_name=str(mat_path))["faces"].T.copy()
    joblib.dump(faces, cache_path, compress=6)
    print("Saved scikit-learn cache:", cache_path)

    # Check that scikit-learn now finds it without downloading
    olivetti = fetch_olivetti_faces(download_if_missing=False)
    print("fetch_olivetti_faces() works:", olivetti.images.shape)

    io.imsave(SAMPLE_PATH, img_as_ubyte(olivetti.images[0]))
    print("Saved sample face:", SAMPLE_PATH)


if __name__ == "__main__":
    main()
