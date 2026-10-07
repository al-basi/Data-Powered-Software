# Data-Powered-Software
IT3212 project repo

## Setup (once per machine)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Then pick `.venv` as the kernel/interpreter in VS Code. New terminals auto-activate it after that, no need to repeat these steps.

## Assignment 2 plan
Before adding and commiting, PLEASE clean the outputs of the notebooks so you dont commit the outputs too !!

Datasets (both from Blackboard):
* **Intel Image Classification** (Intel): natural scenes, used for most tasks.
* **Facial emotion recognition** (Faces): face images, used for PCA and the LBP face example. This dataset only has around 150 images, so maybe it is better to use `olivetti_faces` from sckit since PCA could use more images

| Task | Dataset | Preprocessing | Images |
|---|---|---|---|
| Fourier (DFT, low pass, high pass, compression) | Intel | Grayscale, [0, 1]. Add synthetic noise to one image for the low pass filter. | 1 to 3 |
| PCA | Faces | Grayscale, scale to [0, 1], flatten to one row per image. | A few thousand |
| HOG | Intel | Grayscale. Mix of simple and complex scenes. Parameter sweep on 1 image. | 3 to 4 |
| LBP | Intel + Faces | Grayscale. One scene, one texture (forest or glacier), one face. | 3 to 4 |
| Blob detection | Intel | Grayscale. Same images as contour detection. Parameter sweep on 1 to 2 images. | 4 to 6 |
| Contour detection | Intel | Grayscale. Same images as blob detection. Parameter sweep on 1 to 2 images. | 4 to 6 |

## Data

* `Dataset/` holds the full datasets. It is gitignored, so each person downloads them from Canvas and places them there (`Dataset/Intel/`).
* `samples/` holds the few original images used in the report. It is committed, so the notebooks run for anyone who clones the repo. 

### Olivetti faces (PCA and the LBP face)
`fetch_olivetti_faces()` can fail with `HTTP Error 403`, since figshare blocks downloads from Python. Fix (once per machine):
1. Download `olivettifaces.mat` in the browser from the original source: https://cs.nyu.edu/~roweis/data/olivettifaces.mat (or the figshare copy: https://ndownloader.figshare.com/files/5976027).
2. From the repo folder, with `.venv` active: `python src/setup_olivetti.py`

This puts the file in the scikit-learn cache, so `fetch_olivetti_faces()` works afterwards, and saves `samples/face_0_gray.jpg`.
