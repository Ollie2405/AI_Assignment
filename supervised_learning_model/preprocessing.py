
import os
import numpy as np
import matplotlib.pyplot as plt

# Directories
CLEAN_ROOT = os.path.join("ASL_photos", "clean_dataset")
OUTPUT_ROOT = os.path.join("ASL_photos", "preprocessed")

# Image requirement
IMAGE_SIZE = 256

# Set seed for split, usually 42
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Output directory
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Load clean images
images = []
labels = []
# Check if the cleaned dataset directory exists, otherwise raise an error
if not os.path.isdir(CLEAN_ROOT):
  raise FileNotFoundError(f"Cleaned dataset not found: {CLEAN_ROOT}")

# Iterate through sorted class subdirectories within the dataset root
for class_name in sorted(os.listdir(CLEAN_ROOT)):

  class_path = os.path.join(CLEAN_ROOT, class_name)

  # Skip if it is not a valid directory
  if not os.path.isdir(class_path):
    continue

  # Iterate through sorted image files inside each class directory
  for filename in sorted(os.listdir(class_path)):

    # Process only JPEG image files
    if not filename.lower().endswith(".jpg"):
      continue

    filepath = os.path.join(class_path, filename)

    try:
      # Load the image and convert it into a floating-point NumPy array
      image = plt.imread(filepath)
      image = np.asarray(image, dtype=np.float32)

      # Normalize pixel values to the range [0, 1] if they are on a 0-255 scale
      if image.max() > 1:
        image = image / 255.0

      image = np.clip(image, 0, 1)

      # Convert 2D grayscale images to 3 channels or strip the alpha channel from RGBA images
      if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

      elif image.ndim == 3 and image.shape[-1] == 4:
        image = image[:, :, :3]

      # Verify that the image dimensions match the expected target size
      if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Expected (256, 256, 3), got {image.shape}")

      # Check for invalid or non-finite pixel values (such as NaNs or infinities)
      if not np.all(np.isfinite(image)):
        raise ValueError("Invalid pixel values")

      # Append the successfully processed image and its corresponding label to the lists
      images.append(image)
      labels.append(class_name)

    except Exception as error:
      # Catch and print any loading or validation errors without stopping the loop
      print(f"Unable to load {filepath}: {error}")

# Ensure that at least one image was successfully loaded before proceeding
if len(images) == 0:
  raise ValueError("No cleaned images were loaded. Check CLEAN_ROOT.")

# Convert the Python lists into final NumPy arrays for model training
X = np.asarray(images, dtype=np.float32)
y = np.asarray(labels)

# Print a summary report of the loaded dataset dimensions and totals
print("\nLoaded dataset")
print("Image array shape:", X.shape)
print("Label array shape:", y.shape)
print("Total images:", len(X))

# Pixel normalisation
X = np.clip(X, 0, 1)

print("\nPixel normalisation")
print("Minimum pixel value:", float(X.min()))
print("Maximum pixel value:", float(X.max()))
print("Mean pixel value:", float(X.mean()))
print("Pixel standard deviation:", float(X.std()))


# Label encoding: convert the alphabetic class labels (A–Z)
# into numerical values (0–25), so they can be used by
# machine learning algorithms such as KNN.

# Find all unique class labels in the dataset.
classes = np.unique(y)

# Create a dictionary that assigns each class a unique integer
# For example: A = 0, B = 1, C = 2, ..., Z = 25.
label_mapping = {
    label: index
    for index, label in enumerate(classes)
}

# Replace the original text labels with their numerical values.
# The resulting array uses the int32 data type.
y_encoded = np.array(
    [label_mapping[label] for label in y],
    dtype=np.int32
)

# Display the label encoding results.
print("\nLabel encoding")
print("Number of classes:", len(classes))
print("Label mapping:", label_mapping)

# Class distribution Analysis
# Count the number of samples corresponding to each unique class in the label array
class_counts = np.array([np.sum(y == class_name) for class_name in classes])

# Calculate the percentage share of each class relative to the entire dataset
class_percentages = (class_counts / class_counts.sum()) * 100

print("\nClass distribution")

# Iterate through and print the sample count and percentage for each class
for class_name, count, percentage in zip(classes, class_counts, class_percentages):
  print(f"{class_name}: {count} images ({percentage:.2f}%)")

# Compute and print summary statistics (minimum, maximum, and mean sample counts)
print("Minimum class count:", int(class_counts.min()))
print("Maximum class count:", int(class_counts.max()))
print("Mean class count:", float(class_counts.mean()))

# Check whether the dataset is substantially imbalanced (max count more than twice the min count)
if class_counts.max() > 2 * class_counts.min():
  print("Warning: class distribution is substantially imbalanced.")
else:
  print("Class distribution is reasonably balanced.")

# Set up a matplotlib figure and plot a bar chart representing the ASL class distribution
plt.figure(figsize=(13, 5))
plt.bar(classes, class_counts)
plt.title("ASL Class Distribution")
plt.xlabel("ASL Letter")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.show()

# Stratified training, Validation and Test Split
# Initialize empty lists to store the index positions for each data split
train_indices = []
val_indices = []
test_indices = []

# Iterate through every class by its numerical ID
for class_id in range(len(classes)):

  # Find all sample indices that belong to the current class
  indices = np.where(y_encoded == class_id)[0]

  # Randomly shuffle the indices to ensure unbiased sampling
  np.random.shuffle(indices)

  n = len(indices)

  # Ensure the class has at least 3 samples to safely perform the split
  if n < 3:
    raise ValueError(
        f"Class {classes[class_id]} has only {n} images. "
        "At least 3 are required for this split."
    )

  # Calculate initial split boundaries for 70% training and 15% validation (leaving 15% for test)
  train_end = int(n * 0.70)
  val_end = int(n * 0.85)

  # Enforce safety bounds so each split is guaranteed to receive at least one sample
  train_end = max(1, min(train_end, n - 2))
  val_end = max(train_end + 1, min(val_end, n - 1))

  # Append the partitioned indices to their respective lists
  train_indices.extend(indices[:train_end])
  val_indices.extend(indices[train_end:val_end])
  test_indices.extend(indices[val_end:])

# Convert the collected list indices into NumPy arrays of integer type
train_indices = np.asarray(train_indices, dtype=int)
val_indices = np.asarray(val_indices, dtype=int)
test_indices = np.asarray(test_indices, dtype=int)

# Shuffle each split array independently to randomize sample order
np.random.shuffle(train_indices)
np.random.shuffle(val_indices)
np.random.shuffle(test_indices)

# Index into the feature matrix (X) and label array (y_encoded) to create final subsets
X_train = X[train_indices]
y_train = y_encoded[train_indices]

X_val = X[val_indices]
y_val = y_encoded[val_indices]

X_test = X[test_indices]
y_test = y_encoded[test_indices]

# Helper function to display split distribution
def display_split_distribution(split_name, split_labels):
    # Distribution for split
    print(f"\n{split_name} distribution:")
    # Iterate through classes
    for class_id, class_name in enumerate(classes):
        # Get the sum of split labels equal to the id
        count = np.sum(split_labels == class_id)
        # Print the distribution of the split
        print(f"{class_name}: {count}")

# Display distribution for each split of data
print("\nDataset Split")

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

display_split_distribution("Training", y_train)
display_split_distribution("Validation", y_val)
display_split_distribution("Testing", y_test)

# Training data augmentation

# Helper function to adjust brightness
def adjust_brightness(image, factor):
  # Scale pixel values by a brightness factor and clip them to the valid [0, 1] range
  return np.clip(image * factor, 0, 1)


# Function to translate an image
def translate_image(image, shift_x, shift_y):
  """Translate an image without wrapping pixels around.

  Newly exposed pixels are white.
  """

  height, width = image.shape[:2]

  # Initialize a blank canvas filled with ones (representing a white background)
  translated = np.ones_like(image)

  # Define source and target crop boundaries to shift the image without wrapping
  source_x_start = max(0, -shift_x)
  source_x_end = min(width, width - shift_x)

  source_y_start = max(0, -shift_y)
  source_y_end = min(height, height - shift_y)

  target_x_start = max(0, shift_x)
  target_x_end = min(width, width + shift_x)

  target_y_start = max(0, shift_y)
  target_y_end = min(height, height + shift_y)

  # Copy the valid region of the image onto the new translated position if dimensions are valid
  if source_x_end > source_x_start and source_y_end > source_y_start:
    translated[target_y_start:target_y_end, target_x_start:target_x_end] = (
        image[source_y_start:source_y_end, source_x_start:source_x_end]
    )

  return translated


# Initialize lists to hold augmented training images and corresponding labels
augmented_images = []
augmented_labels = []

# Iterate through each training image and label pair to generate augmented variations
for image, label in zip(X_train, y_train):

  # Keep and append the original image
  augmented_images.append(image)
  augmented_labels.append(label)

  # Generate and append a brighter variant (+15% brightness)
  augmented_images.append(adjust_brightness(image, 1.15))
  augmented_labels.append(label)

  # Generate and append a darker variant (-15% brightness)
  augmented_images.append(adjust_brightness(image, 0.85))
  augmented_labels.append(label)

  # Generate and append a translated variant with a small random positional shift
  shift_x = np.random.randint(-8, 9)
  shift_y = np.random.randint(-8, 9)

  augmented_images.append(translate_image(image, shift_x, shift_y))
  augmented_labels.append(label)

# Convert the expanded lists into final NumPy arrays optimized for model training
X_train_augmented = np.asarray(augmented_images, dtype=np.float32)

y_train_augmented = np.asarray(augmented_labels, dtype=np.int32)

# Visualisation of preprocessing
# Create a figure with a 2x4 grid layout of subplots for displaying sample images
fig, axes = plt.subplots(2, 4, figsize=(12, 7))

# Iterate through each individual subplot axis in the flattened grid
for index, ax in enumerate(axes.flat):

  # Turn off the axis and skip if there are fewer images than available subplot slots
  if index >= len(X_train_augmented):
    ax.axis("off")
    continue

  # Display the preprocessed and augmented image onto the current subplot
  ax.imshow(X_train_augmented[index])

  # Look up the corresponding text label for the current training sample
  class_name = classes[y_train_augmented[index]]

  # Set the subplot title to show the ASL class and hide axis ticks/borders
  ax.set_title(f"ASL: {class_name}")
  ax.axis("off")

# Add an overarching title to the entire grid figure
plt.suptitle("Preprocessed and Augmented Training Images")

# Adjust spacing for clean layout presentation and render the plot
plt.tight_layout()
plt.show()

# Save both original training data and augmented training data.
# Validation and test data are never augmented.

# Construct the full file path for the compressed NumPy dataset archive
output_file = os.path.join(OUTPUT_ROOT, "asl_preprocessed.npz")

# Save all dataset splits (training, augmented training, validation, test)
# along with the class names into a single compressed .npz archive file
np.savez_compressed(
    output_file,
    X_train=X_train,
    y_train=y_train,
    X_train_augmented=X_train_augmented,
    y_train_augmented=y_train_augmented,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    classes=classes,
)


# Summary
print("\nSummary of preprocessing")

print("Training images:", X_train.shape)
print("Augmented training images:", X_train_augmented.shape)

print("Validation images:", X_val.shape)
print("Testing images:", X_test.shape)

print("Image dimensions:", X_train.shape[1:])
print("Number of classes:", len(classes))

print("Saved dataset:", output_file)

print("\nLabel mapping:")

# Iterate through each label and print its encoded value
for label, encoded_value in label_mapping.items():
    print(f"{label}: {encoded_value}")

print("\nPreprocessed data is ready for feature engineering.")