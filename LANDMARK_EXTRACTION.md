# MediaPipe landmark extraction (`landmark_extraction.py`)

CMP-7058A Artificial Intelligence – group D07 – student 100541060

Extracts the 21 MediaPipe hand landmarks from every image in `data/ASL_PROCESSED/A … Z` and writes **63 features per image** (x, y, z of each landmark) with the ASL letter as the label. The images are only read, never changed.

## 1. Installation

Nothing new needs installing if MediaPipe already works in your environment. MediaPipe brings NumPy, Pillow and matplotlib with it, and the script uses only those plus the Python standard library. It doesn't download or install anything itself.

- **MediaPipe:** any version from 0.10.0 up (the Tasks API `HandLandmarker`, as in `auto_crop.py`). Tested with 0.10.21 on Python 3.12 and 1.2.3 on Python 3.13.
- **Model:** `hand_landmarker.task`. The script looks for it, in this order:
  1. `AI_Assignment\hand_landmarker.task` (where `auto_crop.py` expects it)
  2. `AI_Assignment\models\`
  3. the current folder
  4. `Desktop\D07_ASL_TOOL\models\`
  5. `~\.asl_dataset_tool\`

  You can also pass `--model PATH`.

## 2. Running it (PowerShell)

Put `landmark_extraction.py` in the repository root (`Desktop\AI_Assignment`), next to the `data` folder, then:

```powershell
cd $HOME\Desktop\AI_Assignment
python landmark_extraction.py --input ASL_photos/dataset
```

Use the same Python you used for `auto_crop.py` / `prepare_asl_dataset.py`. If that was the environment in `D07_ASL_TOOL`, run:

```powershell
..\D07_ASL_TOOL\.venv\Scripts\python.exe landmark_extraction.py --input ASL_photos/dataset 
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--input` | `data/ASL_PROCESSED` | dataset folder containing A–Z |
| `--output` | `data/landmarks` | where the results go |
| `--model` | searched | path to `hand_landmarker.task` |
| `--layout` | `interleaved` | `interleaved` = x0,y0,z0,…,x20,y20,z20 · `grouped` = x0…x20, y0…y20, z0…z20 |
| `--detection-border` | `0.5` | border used during detection only (see §4); `0` = MediaPipe on the image exactly as stored |
| `--min-confidence` | `0.5` | MediaPipe detection / presence confidence |
| `--no-visualisations` | off | skip the images and charts |

It takes about 15–30 seconds for 260 images.

## 3. Output (`data/landmarks/`)

| File | Contents |
|---|---|
| `asl_landmarks.csv` | **main result** – one row per image: `filename, student_id, x0, y0, z0, …, x20, y20, z20, label, detection_status` (67 columns) |
| `extraction_details.csv` | per image: relative path, hands found, MediaPipe handedness label + score, image size, notes |
| `extraction_summary.txt` / `.json` | totals, successful/failed detections, per-class counts, class distribution, settings (MediaPipe version, model SHA-256, options) |
| `visualisations/landmark_order_reference.png` | one hand with landmarks 0–20 numbered and named |
| `visualisations/overlays/landmarks_A.jpg … Z.jpg` | every image with its detected landmarks (failed ones marked) |
| `visualisations/overview_all_letters.jpg` | one example per letter |
| `visualisations/detection_per_class.png` | success / failed per letter |
| `visualisations/mean_hand_per_class.png` | mean landmark positions per letter |
| `mediapipe_messages.txt` | MediaPipe's own technical log lines (normally ignorable) |

Rerunning regenerates these files. The output is reproducible: the same images and settings give an identical CSV.

On macOS (from the `AI_Assignment` folder):

```bash
source .venv/bin/activate
python landmark_extraction.py --input ASL_photos/dataset
```

**Failed detections** are kept: all 63 values are `0.0` and `detection_status = failed`. Remove them in the Task 6 cleaning step, for example `df[df.detection_status == "success"]`. A file that can't be read at all is also kept as a failed row, with the reason in `extraction_details.csv`.

## 4. Landmark ordering and coordinates

MediaPipe always returns the 21 landmarks in this order:

| Index | Landmark | Index | Landmark | Index | Landmark |
|---|---|---|---|---|---|
| 0 | WRIST | 7 | INDEX_FINGER_DIP | 14 | RING_FINGER_PIP |
| 1 | THUMB_CMC | 8 | INDEX_FINGER_TIP | 15 | RING_FINGER_DIP |
| 2 | THUMB_MCP | 9 | MIDDLE_FINGER_MCP | 16 | RING_FINGER_TIP |
| 3 | THUMB_IP | 10 | MIDDLE_FINGER_PIP | 17 | PINKY_MCP |
| 4 | THUMB_TIP | 11 | MIDDLE_FINGER_DIP | 18 | PINKY_PIP |
| 5 | INDEX_FINGER_MCP | 12 | MIDDLE_FINGER_TIP | 19 | PINKY_DIP |
| 6 | INDEX_FINGER_PIP | 13 | RING_FINGER_MCP | 20 | PINKY_TIP |

So: wrist first, then each finger from thumb to little finger, each running from the knuckle at the base (CMC/MCP) out to the tip. Feature `x5` is the x coordinate of landmark 5 (index finger MCP). In the default `interleaved` layout, feature *k* is landmark *k // 3*, axis *k % 3* (0 = x, 1 = y, 2 = z).

Coordinates are MediaPipe's **normalised image landmarks** for the 256 × 256 image:

- **x, y:** position as a fraction of the image width and height (0–1). Values can sit slightly outside 0–1 if a joint is placed just past the edge.
- **z:** depth relative to the wrist (the wrist is always 0, and negative means closer to the camera), on roughly the same scale as x.

No further normalisation is applied, so the preprocessing step gets the raw MediaPipe values.

**Detection border:** MediaPipe first looks for the palm, and that stage often misses a hand that fills the whole frame, as in tight 256 × 256 crops. So each image is detected with a border of repeated edge pixels added around it (50 % of its size on each side). The hand pixels are untouched. The landmarks are then converted back exactly to the original image's coordinates:

```
x = (x' · W' − pad) / W      y = (y' · H' − pad) / H      z = z' · W' / W
```

Here `'` means the bordered image. Every image is treated the same way. Use `--detection-border 0` to run MediaPipe on the stored image as it is. The setting is recorded in the summary.

## 5. Using the CSV in later modules

```python
from landmark_extraction import load_landmarks

X, y, rows = load_landmarks("data/landmarks/asl_landmarks.csv")                       # successful rows only
X_all, y_all, _ = load_landmarks("data/landmarks/asl_landmarks.csv", include_failed=True)
# X: (n_images, 63) floats in CSV column order, y: letters 'A'...'Z'
```

With pandas:

```python
df = pd.read_csv("data/landmarks/asl_landmarks.csv")
feature_cols = [c for c in df.columns if c[0] in "xyz" and c[1:].isdigit()]   # the 63 features
```

## 6. Verifying the output

1. **Console summary:** successful + failed = total images (260), and every letter shows 10 images.
2. **CSV structure:** in PowerShell,
   ```powershell
   (Get-Content data\landmarks\asl_landmarks.csv).Count     # 261 = header + 260 rows
   ```
   Open it in Excel. There should be 67 columns, labels should match the letter in each file name, and failed rows should be all zeros.
3. **Landmarks sit on the hand:** open `visualisations\overlays\landmarks_A.jpg` … `Z.jpg`. The dots should be on the joints, with the thumb red, index orange, middle yellow, ring green and little finger blue. If a skeleton is clearly on the wrong place, note that image for cleaning.
4. **Ordering:** `visualisations\landmark_order_reference.png` shows landmark numbers 0–20 next to their CSV columns.
5. **Numbers check:**
   ```powershell
   python -c "from landmark_extraction import load_landmarks as L; X,y,_=L('data/landmarks/asl_landmarks.csv'); print(X.shape, sorted(set(y)))"
   ```
6. **Reproducible:** run the script again and compare `Get-FileHash data\landmarks\asl_landmarks.csv` before and after. The hash should be identical.
7. **Originals untouched:** the script never writes inside `data/ASL_PROCESSED`. `git status` should show no changes there.
