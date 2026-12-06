#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Hinger Project
# Coursework 001 for: CMP-7058A Artificial Intelligence
# Includes MediaPipe hand-landmark extraction for Task 5
# @author: D07 (100440269, 100429050, 100423557, and 100541060)
"""
landmark_extraction.py - MediaPipe hand-landmark extraction for the CMP-7058A ASL dataset
=======================================================================================

UEA CMP-7058A Artificial Intelligence, group D07.

Reads every image in the A-Z folders of the processed dataset (default
``ASL_photos/dataset``), runs the Google MediaPipe **Hand Landmarker** on it and
writes one row per image containing the 21 hand landmarks as 63 numbers
(x, y, z for each landmark). Images are only ever read, never modified.

Landmark order (MediaPipe's fixed numbering, index 0-20):

     0 WRIST
     1 THUMB_CMC          2 THUMB_MCP          3 THUMB_IP           4 THUMB_TIP
     5 INDEX_FINGER_MCP   6 INDEX_FINGER_PIP   7 INDEX_FINGER_DIP   8 INDEX_FINGER_TIP
     9 MIDDLE_FINGER_MCP 10 MIDDLE_FINGER_PIP 11 MIDDLE_FINGER_DIP 12 MIDDLE_FINGER_TIP
    13 RING_FINGER_MCP   14 RING_FINGER_PIP   15 RING_FINGER_DIP   16 RING_FINGER_TIP
    17 PINKY_MCP         18 PINKY_PIP         19 PINKY_DIP         20 PINKY_TIP

Feature order in the CSV (default ``--layout interleaved``):
    x0, y0, z0, x1, y1, z1, ..., x20, y20, z20       (landmark by landmark)
With ``--layout grouped``:
    x0 ... x20, y0 ... y20, z0 ... z20               (axis by axis)

Coordinates are MediaPipe's normalised image landmarks for the original image:
    x, y : position as a fraction of the image width / height (0-1; can be slightly
           outside 0-1 if MediaPipe places a joint just beyond the image edge)
    z    : depth relative to the wrist (wrist = 0, smaller = closer to the camera),
           on roughly the same scale as x
No other normalisation is applied here - that belongs to the preprocessing step.

Failed detections are NOT dropped: they get 63 zeros and detection_status = "failed",
so the cleaning step (Task 6) can remove them explicitly.

Outputs (default ``data/landmarks``):
    asl_landmarks.csv          filename, student_id, 63 features, label, detection_status
    extraction_details.csv     per-image diagnostics (hands found, handedness, warnings)
    extraction_summary.txt     totals, per-class counts, class distribution, settings
    extraction_summary.json    the same, machine-readable
    visualisations/            landmark overlays and charts

Usage (from the repository root, with the Python environment you already use):
    python landmark_extraction.py
    python landmark_extraction.py --input ASL_photos/dataset --output data/landmarks
    python landmark_extraction.py --help

Use from other modules:
    from landmark_extraction import load_landmarks
    X, y, rows = load_landmarks("data/landmarks/asl_landmarks.csv")   # successful rows only
"""

from __future__ import annotations

import os

# Quieten MediaPipe's C++ start-up messages (must be set before mediapipe is imported).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:  # Pillow < 9.1
    RESAMPLE = Image.LANCZOS

# =============================================================================
# Constants
# =============================================================================

DEFAULT_STUDENT_ID = "100541060"
GROUP = "D07"
MODULE = "CMP-7058A"
LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
EXPECTED_PER_CLASS = 10
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LANDMARK_NAMES = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)
N_LANDMARKS = 21
N_FEATURES = N_LANDMARKS * 3  # 63

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
# One colour per finger for the overlays (palm/wrist in white).
FINGER_COLOURS = {0: (255, 255, 255), 1: (230, 60, 60), 2: (255, 150, 30), 3: (240, 220, 40),
                  4: (60, 200, 90), 5: (60, 140, 255)}


def finger_of(index: int) -> int:
    """0 = wrist, 1 = thumb, 2 = index, 3 = middle, 4 = ring, 5 = little finger."""
    return 0 if index == 0 else (index - 1) // 4 + 1


STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

FILENAME_RE = re.compile(r"^(?P<sid>[A-Za-z0-9]+)_(?P<letter>[A-Za-z])_(?P<num>\d+)$")


def feature_names(layout: str = "interleaved") -> List[str]:
    """Names of the 63 feature columns in CSV order."""
    if layout == "interleaved":
        return [f"{axis}{i}" for i in range(N_LANDMARKS) for axis in "xyz"]
    if layout == "grouped":
        return [f"{axis}{i}" for axis in "xyz" for i in range(N_LANDMARKS)]
    raise ValueError("layout must be 'interleaved' or 'grouped'")


def flatten(points: np.ndarray, layout: str) -> List[float]:
    """(21, 3) array -> 63 values in the chosen column order."""
    if layout == "interleaved":
        return points.reshape(-1).tolist()
    return points.T.reshape(-1).tolist()


def natural_key(text: str) -> list:
    return [int(t) if t.isdecimal() else t.casefold() for t in re.split(r"(\d+)", text)]


class ToolError(Exception):
    """A problem the user must fix; shown without a traceback."""


# =============================================================================
# MediaPipe
# =============================================================================

def mediapipe_version() -> str:
    try:
        from importlib.metadata import version
        return version("mediapipe")
    except Exception:
        return "unknown"


def find_model(explicit: Optional[str], script_dir: Path) -> Path:
    """Locate hand_landmarker.task without downloading or installing anything."""
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
        raise ToolError(f"Model file not found: {path}")
    candidates = [
        script_dir / MODEL_FILENAME,                                    # repo root (as auto_crop.py uses)
        script_dir / "models" / MODEL_FILENAME,
        Path.cwd() / MODEL_FILENAME,
        script_dir.parent / "D07_ASL_TOOL" / "models" / MODEL_FILENAME,  # downloaded by prepare_asl_dataset.py
        Path.home() / ".asl_dataset_tool" / MODEL_FILENAME,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1_000_000:
            return path
    raise ToolError(
        f"Could not find {MODEL_FILENAME}. Looked in:\n  " + "\n  ".join(str(c) for c in candidates) +
        f"\nPass its location with --model, or download it from\n  {MODEL_URL}\n"
        "and save it next to landmark_extraction.py.")


class NativeStderrToFile:
    """Send MediaPipe's C++ log lines to a file so the console stays readable (no-op if not possible)."""

    def __init__(self, path: Optional[Path]):
        self.path, self._saved, self._fh = path, None, None

    def __enter__(self):
        if self.path is not None:
            try:
                sys.stderr.flush()
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = open(self.path, "ab")
                self._saved = os.dup(2)
                os.dup2(self._fh.fileno(), 2)
            except Exception:
                self._saved = None
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            try:
                sys.stderr.flush()
                os.dup2(self._saved, 2)
                os.close(self._saved)
            except Exception:
                pass
        if self._fh is not None:
            self._fh.close()
        return False


@dataclass
class Detection:
    points: Optional[np.ndarray]     # (21, 3) x, y, z in the ORIGINAL image's normalised coordinates
    hands_found: int = 0
    handedness: str = ""
    handedness_score: Optional[float] = None


class LandmarkExtractor:
    """MediaPipe Tasks-API Hand Landmarker (available in every MediaPipe release since 0.10.0)."""

    def __init__(self, model_path: Path, min_confidence: float = 0.5, detection_border: float = 0.5):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
        except ImportError as exc:
            raise ToolError(f"MediaPipe (Tasks API) could not be imported: {exc}\n"
                            "Run this script with the Python environment where MediaPipe is installed.") from exc
        self.mp = mp
        self.detection_border = detection_border
        self.model_bytes = model_path.read_bytes()  # bytes, not a path: avoids Windows path problems
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self.model_bytes),
            running_mode=vision.RunningMode.IMAGE,   # each photo independently, no tracking
            num_hands=2,                             # so a second hand is noticed and reported
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        try:
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise ToolError(f"MediaPipe could not load the model {model_path}: {exc}") from exc

    def detect(self, rgb: np.ndarray) -> Detection:
        """Run the Hand Landmarker on one RGB image (H, W, 3, uint8).

        With detection_border > 0 the image gets a border of replicated edge pixels before
        detection (MediaPipe's palm detector often misses a hand that fills the whole frame,
        as in tightly cropped images). The hand pixels are unchanged, and the landmarks are
        converted back exactly to the original image's coordinates:
            x = (x' * W' - pad) / W,   y = (y' * H' - pad) / H,   z = z' * W' / W
        where ' marks the bordered image (z is scaled like x, as MediaPipe defines it).
        """
        height, width = rgb.shape[:2]
        pad = int(round(self.detection_border * max(width, height)))
        image = rgb if pad == 0 else np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        result = self.landmarker.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
        hands = result.hand_landmarks or []
        if not hands:
            return Detection(None, 0)
        bw, bh = image.shape[1], image.shape[0]
        candidates = []
        for i, lms in enumerate(hands):
            p = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float64)
            if p.shape != (N_LANDMARKS, 3):
                continue
            p[:, 0] = (p[:, 0] * bw - pad) / width
            p[:, 1] = (p[:, 1] * bh - pad) / height
            p[:, 2] = p[:, 2] * bw / width
            area = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
            label, score = "", None
            if result.handedness and i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = (cat.category_name or cat.display_name or ""), float(cat.score)
            candidates.append((area, p, label, score))
        if not candidates:
            return Detection(None, len(hands))
        area, points, label, score = max(candidates, key=lambda c: c[0])  # the largest hand
        return Detection(points, len(candidates), label, score)

    def close(self) -> None:
        try:
            self.landmarker.close()
        except Exception:
            pass


# =============================================================================
# Finding the images
# =============================================================================

@dataclass
class ImageItem:
    path: Path
    rel_path: str
    label: str


def discover_images(dataset_dir: Path) -> Tuple[List[ImageItem], List[str]]:
    """All images inside the top-level A-Z folders (searched recursively), label = that folder.

    Anything else in the dataset folder (e.g. REVIEW_REQUIRED, reports) is ignored and listed.
    """
    if not dataset_dir.is_dir():
        raise ToolError(f"Dataset folder not found: {dataset_dir}")
    items: List[ImageItem] = []
    ignored: List[str] = []
    for entry in sorted(dataset_dir.iterdir(), key=lambda p: p.name.upper()):
        name = entry.name.strip().upper()
        if not entry.is_dir() or len(name) != 1 or name not in LETTERS:
            ignored.append(entry.name + ("/" if entry.is_dir() else ""))
            continue
        files = [p for p in entry.rglob("*")
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")]
        for path in sorted(files, key=lambda p: natural_key(p.relative_to(entry).as_posix())):
            items.append(ImageItem(path, path.relative_to(dataset_dir).as_posix(), name))
    if not items:
        raise ToolError(f"No images found in A-Z folders under {dataset_dir}")
    return items, ignored


# =============================================================================
# Extraction
# =============================================================================

@dataclass
class Record:
    filename: str
    rel_path: str
    student_id: str
    label: str
    status: str
    points: Optional[np.ndarray]
    hands_found: int = 0
    handedness: str = ""
    handedness_score: Optional[float] = None
    image_size: str = ""
    notes: List[str] = field(default_factory=list)

    def features(self, layout: str) -> List[float]:
        if self.points is None:
            return [0.0] * N_FEATURES
        return flatten(self.points, layout)


def extract_dataset(items: Sequence[ImageItem], extractor: LandmarkExtractor,
                    default_student_id: str) -> List[Record]:
    records: List[Record] = []
    total = len(items)
    current_label, label_ok, label_n = None, 0, 0

    def letter_done():
        if current_label is not None:
            print(f"  {current_label}: {label_ok}/{label_n} hands detected", flush=True)

    for i, item in enumerate(items, start=1):
        if item.label != current_label:
            letter_done()
            current_label, label_ok, label_n = item.label, 0, 0
        notes: List[str] = []
        stem = Path(item.path.name).stem
        match = FILENAME_RE.match(stem)
        if match:
            student_id = match.group("sid")
            if match.group("letter").upper() != item.label:
                notes.append(f"file name says letter {match.group('letter').upper()} but it is in folder "
                             f"{item.label} (label taken from the folder)")
        else:
            student_id = default_student_id
            notes.append(f"file name does not match <studentID>_<LETTER>_<number>; student_id set to "
                         f"{default_student_id}")
        try:
            with Image.open(item.path) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
            size = f"{img.width}x{img.height}"
            detection = extractor.detect(np.asarray(img, dtype=np.uint8))
        except Exception as exc:  # unreadable file: kept as a failed row, never dropped
            size, detection = "", Detection(None, 0)
            notes.append(f"could not read image: {exc}")
        if detection.hands_found > 1:
            notes.append(f"{detection.hands_found} hands detected; the largest was used")
        status = STATUS_SUCCESS if detection.points is not None else STATUS_FAILED
        records.append(Record(item.path.name, item.rel_path, student_id, item.label, status, detection.points,
                              detection.hands_found, detection.handedness, detection.handedness_score,
                              size, notes))
        label_n += 1
        label_ok += status == STATUS_SUCCESS
        if i == total:
            letter_done()
    return records


# =============================================================================
# Output files
# =============================================================================

def writable(path: Path) -> Path:
    """If a file is open in Excel (locked on Windows), write a time-stamped copy instead."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "a", encoding="utf-8"):
            pass
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        print(f"WARNING: {path.name} is open in another program - writing {alt.name} instead.")
        return alt


def write_landmark_csv(records: Sequence[Record], path: Path, layout: str) -> Path:
    """Main output: filename, student_id, 63 features, label, detection_status."""
    path = writable(path)
    header = ["filename", "student_id"] + feature_names(layout) + ["label", "detection_status"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in records:
            writer.writerow([r.filename, r.student_id] + [repr(float(v)) for v in r.features(layout)]
                            + [r.label, r.status])
    return path


def write_details_csv(records: Sequence[Record], path: Path) -> Path:
    path = writable(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "relative_path", "label", "detection_status", "hands_found",
                         "handedness_reported", "handedness_score", "image_size", "notes"])
        for r in records:
            writer.writerow([r.filename, r.rel_path, r.label, r.status, r.hands_found, r.handedness,
                             "" if r.handedness_score is None else round(r.handedness_score, 4),
                             r.image_size, " | ".join(r.notes)])
    return path


def build_summary(records: Sequence[Record], settings: Dict[str, object], ignored: Sequence[str],
                  expected_per_class: int) -> Tuple[str, Dict[str, object]]:
    total = len(records)
    ok = sum(r.status == STATUS_SUCCESS for r in records)
    failed = total - ok
    per_class = {}
    for letter in LETTERS:
        rs = [r for r in records if r.label == letter]
        n_ok = sum(r.status == STATUS_SUCCESS for r in rs)
        per_class[letter] = {"images": len(rs), "success": n_ok, "failed": len(rs) - n_ok}
    failed_files = [r.rel_path for r in records if r.status == STATUS_FAILED]
    notes = [f"{r.rel_path}: {n}" for r in records for n in r.notes]
    wrong_counts = {L: c["images"] for L, c in per_class.items() if c["images"] != expected_per_class}
    student_ids = sorted({r.student_id for r in records})
    handed = {}
    for r in records:
        if r.handedness:
            handed[r.handedness] = handed.get(r.handedness, 0) + 1

    data = {
        "created": settings["created"],
        "group": GROUP, "module": MODULE,
        "total_images": total, "successful_detections": ok, "failed_detections": failed,
        "detection_rate": round(ok / total, 4) if total else 0.0,
        "per_class": per_class,
        "class_distribution_all_images": {L: c["images"] for L, c in per_class.items()},
        "class_distribution_after_removing_failed": {L: c["success"] for L, c in per_class.items()},
        "classes_without_expected_count": wrong_counts,
        "failed_files": failed_files,
        "student_ids": student_ids,
        "handedness_reported": handed,
        "notes": notes,
        "ignored_in_dataset_folder": list(ignored),
        "settings": settings,
        "feature_columns": feature_names(str(settings["layout"])),
        "landmark_names": list(LANDMARK_NAMES),
    }

    lines = [
        "MEDIAPIPE LANDMARK EXTRACTION SUMMARY",
        "=" * 64,
        f"Module {MODULE}   Group {GROUP}   Student ID(s) in data: {', '.join(student_ids)}",
        f"Created: {settings['created']}",
        f"Dataset: {settings['dataset']}",
        f"MediaPipe {settings['mediapipe_version']} (Tasks API, HandLandmarker), Python {settings['python']}",
        f"Model: {settings['model']}  (sha256 {str(settings['model_sha256'])[:16]}...)",
        f"Min. confidence {settings['min_confidence']}, detection border {settings['detection_border']}, "
        f"feature layout '{settings['layout']}'",
        "",
        f"Total images processed : {total}",
        f"Successful detections  : {ok}" + (f"  ({100.0 * ok / total:.1f}%)" if total else ""),
        f"Failed detections      : {failed}  (63 zeros, detection_status = failed; kept for Task 6 cleaning)",
        "",
        "Per-class detection counts / class distribution",
        "Letter | Images | Success | Failed",
        "-------+--------+---------+-------",
    ]
    for letter in LETTERS:
        c = per_class[letter]
        flag = "" if c["images"] == expected_per_class else f"   <- expected {expected_per_class}"
        lines.append(f"{letter:<6} | {c['images']:>6} | {c['success']:>7} | {c['failed']:>6}{flag}")
    lines.append(f"{'Total':<6} | {total:>6} | {ok:>7} | {failed:>6}")
    lines.append("")
    if failed_files:
        lines.append("Failed detections:")
        lines.extend(f"  {f}" for f in failed_files)
        lines.append("")
    if wrong_counts:
        lines.append("Classes without exactly %d images: %s" % (
            expected_per_class, ", ".join(f"{k}={v}" for k, v in wrong_counts.items())))
        lines.append("")
    if notes:
        lines.append("Notes:")
        lines.extend(f"  {n}" for n in notes)
        lines.append("")
    if ignored:
        lines.append("Ignored (not an A-Z folder): " + ", ".join(ignored))
        lines.append("")
    if handed:
        lines.append("Handedness label reported by MediaPipe (information only; it depends on whether the "
                     "image is mirrored): " + ", ".join(f"{k} {v}" for k, v in sorted(handed.items())))
        lines.append("")
    lines.append("Feature columns: " + ", ".join(feature_names(str(settings["layout"]))[:6]) + ", ..., " +
                 ", ".join(feature_names(str(settings["layout"]))[-3:]))
    lines.append("Landmark index -> name: " + ", ".join(f"{i} {n}" for i, n in enumerate(LANDMARK_NAMES)))
    return "\n".join(lines) + "\n", data


# =============================================================================
# Visualisations
# =============================================================================

def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_hand(img: Image.Image, points: np.ndarray, numbers: bool = False, scale: float = 1.0) -> Image.Image:
    """Draw the 21 landmarks and connections, coloured by finger."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    xy = [(float(p[0]) * w, float(p[1]) * h) for p in points]
    for a, b in HAND_CONNECTIONS:
        colour = FINGER_COLOURS[finger_of(b)] if finger_of(a) == finger_of(b) or a == 0 else (255, 255, 255)
        draw.line([xy[a], xy[b]], fill=colour, width=max(2, int(2 * scale)))
    font = _font(int(13 * scale))
    for i, (x, y) in enumerate(xy):
        r = 3.5 * scale
        draw.ellipse([x - r, y - r, x + r, y + r], fill=FINGER_COLOURS[finger_of(i)], outline=(0, 0, 0))
        if numbers:
            draw.text((x + r + 1, y - r - 2), str(i), fill=(0, 0, 0), font=font,
                      stroke_width=2, stroke_fill=(255, 255, 255))
    return out


def make_visualisations(records: Sequence[Record], dataset_dir: Path, out_dir: Path,
                        expected_per_class: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(exist_ok=True)
    made: List[Path] = []
    tile, gap, label_h = 256, 8, 22
    font, big = _font(14), _font(22)

    def load(r: Record) -> Image.Image:
        with Image.open(dataset_dir / r.rel_path) as im:
            return ImageOps.exif_transpose(im).convert("RGB").resize((tile, tile), RESAMPLE)

    def tile_for(r: Record) -> Image.Image:
        img = load(r)
        if r.points is not None:
            return draw_hand(img, r.points)
        dark = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.55)
        d = ImageDraw.Draw(dark)
        d.text((60, 115), "NO HAND DETECTED", fill=(255, 90, 90), font=font)
        return dark

    # 1. One sheet per letter: every image with its landmarks.
    for letter in LETTERS:
        rs = [r for r in records if r.label == letter]
        if not rs:
            continue
        cols = 5
        rows = (len(rs) + cols - 1) // cols
        sheet = Image.new("RGB", (gap + cols * (tile + gap), 44 + rows * (tile + label_h + gap)), (245, 245, 245))
        d = ImageDraw.Draw(sheet)
        ok = sum(r.status == STATUS_SUCCESS for r in rs)
        d.text((gap, 10), f"Letter {letter}: landmarks detected in {ok}/{len(rs)} images", fill=(0, 0, 0), font=big)
        for i, r in enumerate(rs):
            x, y = gap + (i % cols) * (tile + gap), 44 + (i // cols) * (tile + label_h + gap)
            sheet.paste(tile_for(r), (x, y))
            colour = (30, 140, 60) if r.status == STATUS_SUCCESS else (200, 40, 40)
            d.rectangle([x - 2, y - 2, x + tile + 1, y + tile + 1], outline=colour, width=2)
            d.text((x, y + tile + 3), f"{r.filename}  [{r.status}]", fill=colour, font=font)
        path = out_dir / "overlays" / f"landmarks_{letter}.jpg"
        sheet.save(path, quality=90)
        made.append(path)

    # 2. One example of every letter.
    cols, t2 = 7, 200
    sheet = Image.new("RGB", (gap + cols * (t2 + gap), 44 + 4 * (t2 + label_h + gap)), (245, 245, 245))
    d = ImageDraw.Draw(sheet)
    d.text((gap, 10), "Extracted landmarks - first successful image of each letter", fill=(0, 0, 0), font=big)
    for i, letter in enumerate(LETTERS):
        x, y = gap + (i % cols) * (t2 + gap), 44 + (i // cols) * (t2 + label_h + gap)
        good = [r for r in records if r.label == letter and r.status == STATUS_SUCCESS]
        if good:
            sheet.paste(draw_hand(load(good[0]), good[0].points).resize((t2, t2), RESAMPLE), (x, y))
            d.text((x, y + t2 + 3), f"{letter}  ({good[0].filename})", fill=(0, 0, 0), font=font)
        else:
            d.rectangle([x, y, x + t2, y + t2], fill=(90, 90, 90))
            d.text((x, y + t2 + 3), f"{letter}  (no successful detection)", fill=(200, 40, 40), font=font)
    path = out_dir / "overview_all_letters.jpg"
    sheet.save(path, quality=90)
    made.append(path)

    # 3. Landmark numbering reference (explains the feature order).
    good = [r for r in records if r.status == STATUS_SUCCESS]
    if good:
        # the most open hand (fingertips furthest from the wrist) shows the numbering most clearly
        ref = max(good, key=lambda r: float(np.mean(np.linalg.norm(
            r.points[[4, 8, 12, 16, 20], :2] - r.points[0, :2], axis=1))))
        with Image.open(dataset_dir / ref.rel_path) as im:
            big_img = ImageOps.exif_transpose(im).convert("RGB").resize((640, 640), RESAMPLE)
        big_img = draw_hand(big_img, ref.points, numbers=True, scale=2.2)
        panel = Image.new("RGB", (640 + 360, 640), (255, 255, 255))
        panel.paste(big_img, (0, 0))
        d = ImageDraw.Draw(panel)
        d.text((660, 14), "MediaPipe landmark order", fill=(0, 0, 0), font=big)
        for i, name in enumerate(LANDMARK_NAMES):
            y = 56 + i * 27
            d.ellipse([662, y + 3, 676, y + 17], fill=FINGER_COLOURS[finger_of(i)], outline=(0, 0, 0))
            d.text((686, y), f"{i:>2}  {name}   ->  x{i}, y{i}, z{i}", fill=(0, 0, 0), font=font)
        d.text((660, 56 + 21 * 27 + 6), f"example: {ref.filename}", fill=(90, 90, 90), font=font)
        path = out_dir / "landmark_order_reference.png"
        panel.save(path)
        made.append(path)

    # 4./5. Charts (matplotlib comes with MediaPipe; skipped if it is missing).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  (charts skipped: matplotlib unavailable - {exc})")
        return made

    succ = [sum(r.label == L and r.status == STATUS_SUCCESS for r in records) for L in LETTERS]
    fail = [sum(r.label == L and r.status == STATUS_FAILED for r in records) for L in LETTERS]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(LETTERS, succ, color="#2e8b57", label="success")
    ax.bar(LETTERS, fail, bottom=succ, color="#d9534f", label="failed")
    ax.axhline(expected_per_class, color="grey", linestyle="--", linewidth=1, label=f"expected ({expected_per_class})")
    for i, (s, f) in enumerate(zip(succ, fail)):
        if f:
            ax.text(i, s + f + 0.1, str(f), ha="center", va="bottom", fontsize=8, color="#d9534f")
    ax.set_xlabel("ASL letter (class)")
    ax.set_ylabel("Images")
    ax.set_title(f"Hand landmark detection per class ({sum(succ)} success, {sum(fail)} failed)")
    ax.set_ylim(0, max([expected_per_class] + [s + f for s, f in zip(succ, fail)]) + 1.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    fig.tight_layout()
    path = out_dir / "detection_per_class.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    made.append(path)

    fig, axes = plt.subplots(4, 7, figsize=(14, 8.5))
    for ax, letter in zip(axes.flat, LETTERS + ("", "")):
        ax.set_xticks([])
        ax.set_yticks([])
        if not letter:
            ax.axis("off")
            continue
        pts = [r.points for r in records if r.label == letter and r.points is not None]
        ax.set_title(f"{letter} (n={len(pts)})", fontsize=10)
        if not pts:
            continue
        for p in pts:  # every successful image, faint
            ax.scatter(p[:, 0], p[:, 1], s=2, color="grey", alpha=0.35)
        mean = np.mean(pts, axis=0)
        for a, b in HAND_CONNECTIONS:
            ax.plot(mean[[a, b], 0], mean[[a, b], 1], color=np.array(FINGER_COLOURS[finger_of(b)]) / 255.0, lw=2)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)  # image coordinates: y grows downwards
        ax.set_aspect("equal")
    fig.suptitle("Mean landmark positions per letter (lines) over all successful images (grey dots)")
    fig.tight_layout()
    path = out_dir / "mean_hand_per_class.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    made.append(path)
    return made


# =============================================================================
# Loading the CSV in later modules
# =============================================================================

def load_landmarks(csv_path, include_failed: bool = False):
    """Read asl_landmarks.csv for preprocessing / classification.

    Returns (X, y, rows):
        X    : float array (n_images, 63) in the CSV's feature column order
        y    : array of ASL letters
        rows : list of dicts with filename, student_id, label, detection_status
    Failed detections are left out unless include_failed=True.
    """
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        feature_cols = [c for c in reader.fieldnames or [] if re.fullmatch(r"[xyz]\d{1,2}", c)]
        if len(feature_cols) != N_FEATURES:
            raise ValueError(f"expected {N_FEATURES} feature columns, found {len(feature_cols)}")
        X, y, rows = [], [], []
        for row in reader:
            if row["detection_status"] != STATUS_SUCCESS and not include_failed:
                continue
            X.append([float(row[c]) for c in feature_cols])
            y.append(row["label"])
            rows.append({k: row[k] for k in ("filename", "student_id", "label", "detection_status")})
    return np.array(X, dtype=np.float64).reshape(-1, N_FEATURES), np.array(y), rows


# =============================================================================
# Command line
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract 21 MediaPipe hand landmarks (63 features) from the ASL A-Z dataset.")
    parser.add_argument("--input", default=str(script_dir / "ASL_photos" / "dataset"),
                        help="dataset folder containing A-Z (default: ASL_photos/dataset next to this script)")
    parser.add_argument("--output", default=str(script_dir / "data" / "landmarks"),
                        help="output folder (default: data/landmarks next to this script)")
    parser.add_argument("--model", help=f"path to {MODEL_FILENAME} (searched for automatically if omitted)")
    parser.add_argument("--layout", choices=("interleaved", "grouped"), default="interleaved",
                        help="feature order: interleaved = x0,y0,z0,...,x20,y20,z20 (default); "
                             "grouped = x0..x20,y0..y20,z0..z20")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="MediaPipe detection/presence confidence (default 0.5)")
    parser.add_argument("--detection-border", type=float, default=0.5,
                        help="border added around each image during detection only, as a fraction of its "
                             "size (default 0.5; 0 = run MediaPipe on the image exactly as stored)")
    parser.add_argument("--student-id", default=DEFAULT_STUDENT_ID,
                        help="used only if a file name does not start with a student ID")
    parser.add_argument("--expected-per-class", type=int, default=EXPECTED_PER_CLASS)
    parser.add_argument("--no-visualisations", action="store_true")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    if not 0.0 <= args.detection_border <= 2.0:
        raise ToolError("--detection-border must be between 0 and 2")
    if not 0.05 <= args.min_confidence <= 0.95:
        raise ToolError("--min-confidence must be between 0.05 and 0.95")

    dataset_dir = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    try:
        inside = out_dir.relative_to(dataset_dir).parts
    except ValueError:
        inside = None
    if inside is not None and (not inside or inside[0].strip().upper() in LETTERS):
        raise ToolError("Choose an output folder outside the dataset's A-Z image folders.")
    items, ignored = discover_images(dataset_dir)
    model_path = find_model(args.model, script_dir)

    print(f"Dataset : {dataset_dir}  ({len(items)} images in A-Z folders)")
    print(f"Model   : {model_path}")
    print(f"Output  : {out_dir}")
    print(f"MediaPipe {mediapipe_version()} - extracting landmarks...")

    out_dir.mkdir(parents=True, exist_ok=True)
    with NativeStderrToFile(out_dir / "mediapipe_messages.txt"):
        extractor = LandmarkExtractor(model_path, args.min_confidence, args.detection_border)
        try:
            records = extract_dataset(items, extractor, args.student_id)
        finally:
            extractor.close()

    settings = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset_dir),
        "mediapipe_version": mediapipe_version(),
        "python": platform.python_version(),
        "model": str(model_path),
        "model_sha256": hashlib.sha256(extractor.model_bytes).hexdigest(),
        "min_confidence": args.min_confidence,
        "detection_border": args.detection_border,
        "layout": args.layout,
        "running_mode": "IMAGE",
        "coordinates": "normalised image landmarks (x, y fraction of width/height; z relative to wrist)",
    }
    csv_path = write_landmark_csv(records, out_dir / "asl_landmarks.csv", args.layout)
    details_path = write_details_csv(records, out_dir / "extraction_details.csv")
    text, data = build_summary(records, settings, ignored, args.expected_per_class)
    summary_path = writable(out_dir / "extraction_summary.txt")
    summary_path.write_text(text, encoding="utf-8")
    writable(out_dir / "extraction_summary.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    visuals: List[Path] = []
    if not args.no_visualisations:
        print("Creating visualisations...")
        visuals = make_visualisations(records, dataset_dir, out_dir / "visualisations", args.expected_per_class)

    print()
    print(text)
    print(f"Landmark CSV   : {csv_path}")
    print(f"Details CSV    : {details_path}")
    print(f"Summary        : {summary_path}")
    if visuals:
        print(f"Visualisations : {out_dir / 'visualisations'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ToolError as err:
        print(f"\nERROR: {err}\n")
        sys.exit(1)
