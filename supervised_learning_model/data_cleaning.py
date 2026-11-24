import os
import hashlib
import numpy as np
import matplotlib.pyplot as plt

# Directories
SOURCE_ROOT = os.path.join("ASL_photos", "dataset")
CLEAN_ROOT = os.path.join("ASL_photos", "clean_dataset")

# List of valid photo formats
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Image requirements
TARGET_SIZE = 256
MIN_RESOLUTION = 64
MIN_ASPECT_RATIO = 0.2
MAX_ASPECT_RATIO = 5.0

BLANK_THRESHOLD = 0.015

# Near-duplicate threshold: lower means stricter matching.
NEAR_DUPLICATE_THRESHOLD = 0.015

# Image resizing helper
def resize_bilinear(image, new_height, new_width):
  """Resize an RGB image using NumPy bilinear interpolation."""

  # Extract original spatial dimensions (height, width)
  old_height, old_width = image.shape[:2]

  # Map target coordinates to the original image coordinate space
  y_positions = np.linspace(0, old_height - 1, new_height)
  x_positions = np.linspace(0, old_width - 1, new_width)

  # Find integer indices of the top-left bounding pixels (floor operation)
  y0 = np.floor(y_positions).astype(int)
  x0 = np.floor(x_positions).astype(int)

  # Find bottom-right bounding pixels, clipped to stay within image boundaries
  y1 = np.minimum(y0 + 1, old_height - 1)
  x1 = np.minimum(x0 + 1, old_width - 1)

  # Compute fractional distances for weighting, expanded for RGB channel broadcasting
  y_weight = (y_positions - y0)[:, None, None]
  x_weight = (x_positions - x0)[None, :, None]

  # Gather the four surrounding corner pixels for all target locations at once
  top_left = image[y0[:, None], x0[None, :]]
  top_right = image[y0[:, None], x1[None, :]]
  bottom_left = image[y1[:, None], x0[None, :]]
  bottom_right = image[y1[:, None], x1[None, :]]

  # Perform horizontal interpolation across top and bottom edges
  top = top_left * (1 - x_weight) + top_right * x_weight
  bottom = bottom_left * (1 - x_weight) + bottom_right * x_weight

  # Perform vertical interpolation between the top and bottom results
  resized = top * (1 - y_weight) + bottom * y_weight

  # Clamp values to valid pixel range [0, 1] and cast to float32
  return np.clip(resized, 0, 1).astype(np.float32)


# Prepare RGB helper function

def prepare_rgb(image):
  """Convert an image to three-channel RGB in the range 0-1."""

  # Convert the input image into a floating-point NumPy array
  image = np.asarray(image, dtype=np.float32)

  # Check if the image array contains any data
  if image.size == 0:
    raise ValueError("Empty image")

  # Verify that all pixel values are finite numbers (no NaNs or infinities)
  if not np.all(np.isfinite(image)):
    raise ValueError("Image contains invalid pixel values")

  # Normalize pixel values from a 0-255 range down to 0-1 if required
  if image.max() > 1.0:
    image = image / 255.0

  # Clamp values to guarantee they remain within the valid [0, 1] interval
  image = np.clip(image, 0, 1)

  # Convert 2D grayscale images into 3 channels by stacking the data
  if image.ndim == 2:
    image = np.stack([image] * 3, axis=-1)

  # Convert single-channel 3D images (shape with last dimension 1) into 3 channels
  elif image.ndim == 3 and image.shape[-1] == 1:
    image = np.repeat(image, 3, axis=-1)

  # Blend RGBA images (4 channels) with a white background using the alpha channel
  elif image.ndim == 3 and image.shape[-1] == 4:
    rgb = image[:, :, :3]
    alpha = image[:, :, 3:4]
    image = rgb * alpha + (1 - alpha)

  # Confirm that the final array structure meets the 3-channel standard
  if image.ndim != 3 or image.shape[-1] != 3:
    raise ValueError("Unsupported image channel format")

  # Return the processed array explicitly cast as float32
  return image.astype(np.float32)

# Stamardise image function

def standardise_image(image):
  """Resize the full image, preserve its aspect ratio,

  and center it on a white 256 x 256 canvas.
  """
  height, width = image.shape[:2]

  # Compute the scaling factor to fit the image within the target size
  scale = min(TARGET_SIZE / width, TARGET_SIZE / height)

  # Calculate new scaled dimensions
  new_width = max(1, min(TARGET_SIZE, int(round(width * scale))))
  new_height = max(1, min(TARGET_SIZE, int(round(height * scale))))

  # Resize using bilinear interpolation
  resized = resize_bilinear(image, new_height, new_width)

  # Create a blank white canvas of the target size
  canvas = np.ones((TARGET_SIZE, TARGET_SIZE, 3), dtype=np.float32)

  # Calculate offsets to center the image on the canvas
  y_offset = (TARGET_SIZE - new_height) // 2
  x_offset = (TARGET_SIZE - new_width) // 2

  # Place the resized image onto the center of the white canvas
  canvas[
      y_offset : y_offset + new_height, x_offset : x_offset + new_width
  ] = resized

  return canvas


# Comparison function
def make_thumbnail(image, size=32):
  """Create a small grayscale thumbnail for comparison."""

  # Convert the RGB image to grayscale using standard luminance weights (Rec. 601)
  gray = (
      0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
  )

  # Generate evenly spaced row indices to subsample the image vertically
  y = np.linspace(0, gray.shape[0] - 1, size).astype(int)
  # Generate evenly spaced column indices to subsample the image horizontally
  x = np.linspace(0, gray.shape[1] - 1, size).astype(int)

  # Extract the subsampled grid using np.ix_ to construct and return the thumbnail
  return gray[np.ix_(y, x)]

# Detect duplicate helper function
def is_near_duplicate(thumbnail, previous_thumbnails):
  """Compare a thumbnail with previously accepted images."""

  # Iterate through each previously processed thumbnail in the collection
  for previous in previous_thumbnails:

    # Calculate the mean absolute difference (average pixel-by-pixel deviation) between thumbnails
    difference = np.mean(np.abs(thumbnail - previous))

    # Check if the difference is smaller than the allowed duplication threshold
    if difference < NEAR_DUPLICATE_THRESHOLD:
      return True  # Return True if a sufficiently similar image is found

  # Return False if the thumbnail is distinct from all previous images
  return False

# If dataset is not found raise error
if not os.path.isdir(SOURCE_ROOT):
    raise FileNotFoundError(
        f"Original dataset not found: {SOURCE_ROOT}"
    )

# Clear previous cleaned output to prevent stale images.
# If path exists
if os.path.exists(CLEAN_ROOT):
  # Iteratre through the directory tree from the bottom
  # Files and subfolders are deleted before their parent directories are removed.
  for root, dirs, files in os.walk(CLEAN_ROOT, topdown=False):

    # Iterate through and delete every individual file in the current folder
    for filename in files:
      os.remove(os.path.join(root, filename))

    # Iterate through and remove every subdirectory after its contents have been cleared
    for directory in dirs:
      os.rmdir(os.path.join(root, directory))

# Make a clean directory of the cleaned images
os.makedirs(CLEAN_ROOT, exist_ok=True)

# Debugging
overall = {
    "kept": 0,
    "skipped": 0,
    "exact_duplicates": 0,
    "near_duplicates": 0,
    "fallback_localisation": 0
}
# Metrics record
class_metrics = {}

# Iterate recursively through all directories and files starting from the root
for root, dirs, files in os.walk(SOURCE_ROOT):

  # Sort directories alphabetically
  dirs.sort()

  # Filter and sort valid image files based on valid image extensions
  image_files = sorted([
      filename
      for filename in files
      if filename.lower().endswith(VALID_EXTENSIONS)
  ])

  # Skip to the next directory if no valid images are found
  if not image_files:
    continue

  # Determine the relative path of the current subfolder
  relative_path = os.path.relpath(root, SOURCE_ROOT)

  # Construct the corresponding output directory path and create it if missing
  output_folder = os.path.join(CLEAN_ROOT, relative_path)
  os.makedirs(output_folder, exist_ok=True)

  # Initialize tracking structures for deduplication and metrics within this folder
  seen_hashes = set()
  seen_thumbnails = []

  # Define class metrics using the relative path
  class_metrics[relative_path] = {
      "brightness": [],
      "contrast": [],
      "outlier_candidates": [],
  }

  # Process each image file in the current directory
  for filename in image_files:
    
    # Get file path
    filepath = os.path.join(root, filename)

    try:
      # Load and preprocess the image into normalized RGB format.
      image = prepare_rgb(plt.imread(filepath))

      height, width = image.shape[:2]

      # Reject images that fall below the minimum resolution requirement
      if min(height, width) < MIN_RESOLUTION:
        raise ValueError("Resolution too small")

      aspect_ratio = width / height

      # Reject images with extreme or out-of-bounds aspect ratios
      if not MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
        raise ValueError("Extreme aspect ratio")

      # Reject blank, solid-color, or extremely low-variance images
      if np.std(image) < BLANK_THRESHOLD:
        raise ValueError("Blank or solid-colour image")

      # Detect exact duplicates using an MD5 hash of the normalized pixel bytes
      image_hash = hashlib.md5(image.tobytes()).hexdigest()

      if image_hash in seen_hashes:
        overall["exact_duplicates"] += 1
        raise ValueError("Exact duplicate")

      seen_hashes.add(image_hash)

      # Generate a thumbnail to check for near-duplicates
      thumbnail = make_thumbnail(image)

      if is_near_duplicate(thumbnail, seen_thumbnails):
        overall["near_duplicates"] += 1
        raise ValueError("Near duplicate")

      seen_thumbnails.append(thumbnail)

      # Calculate image brightness and contrast metrics
      brightness = float(np.mean(image))
      contrast = float(np.std(image))

      class_metrics[relative_path]["brightness"].append(brightness)
      class_metrics[relative_path]["contrast"].append(contrast)

      # Center, crop, and resize the hand estimate onto a standard canvas
      clean_image = standardise_image(image)

      # Verify that the final processed image meets the exact target dimensions
      if clean_image.shape != (TARGET_SIZE, TARGET_SIZE, 3):
        raise ValueError("Output dimensions are incorrect")

      # Define the output base filename and append a suffix if a collision occurs
      base_name = os.path.splitext(filename)[0]
      output_name = base_name + ".jpg"
      output_path = os.path.join(output_folder, output_name)

      suffix = 1
      while os.path.exists(output_path):
        output_name = f"{base_name}_{suffix}.jpg"
        output_path = os.path.join(output_folder, output_name)
        suffix += 1

      # Save the cleaned and standardized image to disk
      plt.imsave(output_path, clean_image)

      overall["kept"] += 1

    except Exception as error:
      # Catch and log any failures, incrementing the skip counter
      overall["skipped"] += 1
      print(f"Skipped {relative_path}/{filename}: {error}")


# Function to check for outliers
def check_outliers(values):
  """Identify potential outliers using the median absolute deviation.

  This flags observations for inspection rather than deleting them.
  """

  # Convert input values into a float32 NumPy array
  values = np.asarray(values, dtype=np.float32)

  # Return an empty list if there are too few data points to reliably detect outliers
  if len(values) < 4:
    return []

  # Calculate the median and the Median Absolute Deviation (MAD)
  median = np.median(values)
  mad = np.median(np.abs(values - median))

  # Return an empty list if MAD is zero (all values are identical) to avoid division by zero
  if mad == 0:
    return []

  # Compute modified Z-scores using the standard consistency factor (0.6745 for normal distributions)
  scores = 0.6745 * np.abs(values - median) / mad

  # Return the indices of elements where the robust score exceeds the 3.5 threshold
  return np.where(scores > 3.5)[0].tolist()

# Data analysis
print("\nCleaning results")
print("Images kept:", overall["kept"])
print("Images skipped:", overall["skipped"])
print("Exact duplicates:", overall["exact_duplicates"])
print("Near duplicates:", overall["near_duplicates"])
print("Images using fallback localisation:", overall["fallback_localisation"])

print("\nOutlier Analysis")
# Iterate through class, metrics in class metric items
for class_name, metrics in class_metrics.items():
    # Checks for outliers
    brightness_outliers = check_outliers(metrics["brightness"])
    contrast_outliers = check_outliers(metrics["contrast"])

    print(f"\nClass: {class_name}")
    print("Accepted brightness measurements:", len(metrics["brightness"]))
    print("Potential brightness outliers:", len(brightness_outliers))
    print("Potential contrast outliers:", len(contrast_outliers))
    
    # If there are either contrast or brightness highlight for review
    if brightness_outliers or contrast_outliers:
        print("Review these classes for unusual lighting or image quality.")

# Saved to cleaned_dataset file
print("\nCleaned images saved to:", CLEAN_ROOT)
