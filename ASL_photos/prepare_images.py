
from pathlib import Path
from PIL import Image, ImageOps

STUDENT_ID = "100440269"  
BASE = Path(__file__).resolve().parent          
SOURCE = BASE / "cropped"           # folders A..Z with your cropped photos
TARGET = BASE / "dataset"           # final folders A..Z are created here
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

for letter in LETTERS:
    folder = SOURCE / letter
    if not folder.exists():
        print(f"⚠️  Missing folder: {folder}")
        continue

    photos = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(photos) != 10:
        print(f"⚠️  {letter}: found {len(photos)} photos, expected 10")

    out_dir = TARGET / letter
    out_dir.mkdir(parents=True, exist_ok=True)

    for number, path in enumerate(photos, start=1):
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)   # fix phone rotation (otherwise some photos come out sideways)
        img = img.convert("RGB")

        width, height = img.size
        if width != height:                  # safety: crop the centre to a square if needed
            print(f"⚠️  {path.name} is not square ({width}x{height}), centre-cropping it")
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            img = img.crop((left, top, left + side, top + side))

        img = img.resize((256, 256), Image.LANCZOS)
        new_name = f"{STUDENT_ID}_{letter}_{number}.jpg"
        img.save(out_dir / new_name, quality=95)

    print(f"✅ {letter}: {len(photos)} photos saved")