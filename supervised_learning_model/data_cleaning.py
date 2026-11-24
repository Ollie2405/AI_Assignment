import os
import imagehash
import numpy as np
from PIL import Image, ImageOps

SOURCE_ROOT = os.path.join("ASL_photos", "dataset")
CLEAN_ROOT = os.path.join("ASL_photos", "clean_dataset")

HASH_THRESHOLD = 4  
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

stats = {"kept": 0, "skipped": 0}

for root, dirs, files in os.walk(SOURCE_ROOT):
  # Filter to valid image files only
  image_files = [f for f in files if f.lower().endswith(VALID_EXTENSIONS)]
  if not image_files:
    continue

  # Recreate the exact subfolder path
  rel_path = os.path.relpath(root, SOURCE_ROOT)
  target_dir = os.path.join(CLEAN_ROOT, rel_path)
  os.makedirs(target_dir, exist_ok=True)

  # Track duplicates within each individual letter folder
  seen_hashes = []

  for filename in image_files:
    filepath = os.path.join(root, filename)

    try:
      # Check for corruption
      with Image.open(filepath) as img:
        img.verify()

      img = Image.open(filepath)
      img.load()

      # Fix EXIF orientation & standardize to RGB
      img = ImageOps.exif_transpose(img)
      if img.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
          img = img.convert("RGBA")
        background.paste(img, mask=img.split()[-1])
        img = background
      elif img.mode != "RGB":
        img = img.convert("RGB")

      # Filter resolution, aspect ratio, and blank frames
      w, h = img.size
      aspect_ratio = w / h
      pixel_std = np.std(np.array(img))

      if w < 64 or h < 64:
        raise ValueError("Resolution too small")
      if aspect_ratio > 5.0 or aspect_ratio < 0.2:
        raise ValueError("Extreme aspect ratio")
      if pixel_std < 2.0:
        raise ValueError("Blank or solid-colour image")

      # Check for perceptual duplicates within this class
      img_hash = imagehash.phash(img)
      if any(
          (img_hash - existing) <= HASH_THRESHOLD for existing in seen_hashes
      ):
        raise ValueError("Duplicate image")
      seen_hashes.append(img_hash)

      # Save cleaned image as standardized JPEG
      clean_name = os.path.splitext(filename)[0] + ".jpg"
      img.save(os.path.join(target_dir, clean_name), "JPEG", quality=95)
      stats["kept"] += 1

    except Exception as e:
      print(f"Skipped [{rel_path}/{filename}]: {e}")
      stats["skipped"] += 1

print(f"\nDone! Kept: {stats['kept']} | Skipped: {stats['skipped']}")