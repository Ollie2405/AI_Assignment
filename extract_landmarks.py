# ------------------------------------------------------------
# Group: D07 | Student ID: 100440269 | Partners: [IDs]
# extract_landmarks.py — Task 5: run MediaPipe Hand Landmarker on every image
# and save the 21 (x, y, z) landmarks as one row per image in landmarks.csv
# ------------------------------------------------------------

from pathlib import Path
import csv
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

BASE = Path(__file__).resolve().parent
MODEL = BASE / "hand_landmarker.task"
DATASET = BASE / "ASL_photos" / "dataset"
OUTPUT = BASE / "landmarks.csv"

# Column names: filename, student_id, x0, y0, z0, x1, ..., z20, label
header = ["filename", "student_id"]
for i in range(21):
    header += [f"x{i}", f"y{i}", f"z{i}"]
header.append("label")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL)),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1)

rows = []
failed = []

with HandLandmarker.create_from_options(options) as landmarker:
    for letter_folder in sorted(DATASET.iterdir()):
        if not letter_folder.is_dir():
            continue
        letter = letter_folder.name                     # the folder name is the label

        for path in sorted(letter_folder.glob("*.jpg")):
            image = mp.Image.create_from_file(str(path))
            result = landmarker.detect(image)

            if result.hand_landmarks:                   # hand found: 21 points x 3 = 63 numbers
                values = []
                for point in result.hand_landmarks[0]:
                    values += [point.x, point.y, point.z]
            else:                                       # no hand found: 63 zeros (brief, Task 5)
                values = [0.0] * 63
                failed.append(path.name)

            student_id = path.stem.split("_")[0]        # "100440269_A_1" -> "100440269"
            rows.append([path.name, student_id] + values + [letter])

with open(OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"\n✅ Saved {len(rows)} rows to {OUTPUT.name}")
print(f"❌ No hand found in {len(failed)} images:")
for name in failed:
    print("   ", name)