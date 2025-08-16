import os
import shutil
import random
import math

print("--- Dataset Splitter Script Started ---")

# --- Configuration ---
original_train_dir = 'dataset/train'
output_root = 'dataset_subsets'
NUM_SUBSETS = 5

# --- Safety Check ---
if not os.path.isdir(original_train_dir):
    print(f"ERROR: Original training directory not found at '{original_train_dir}'")
    exit()

# --- Create root output directory ---
if os.path.exists(output_root):
    print(f"'{output_root}' directory already exists. Deleting it to start fresh.")
    shutil.rmtree(output_root)
os.makedirs(output_root, exist_ok=True)
print(f"Created main output folder: '{output_root}'")


# --- Get class names ---
class_names = [d for d in os.listdir(original_train_dir) if not d.startswith('.')]
print(f"Found classes: {class_names}")

# --- Process each class ---
for class_name in class_names:
    print(f"\nProcessing class: {class_name}")
    
    # Get all image paths for the current class
    class_dir = os.path.join(original_train_dir, class_name)
    images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(images)
    
    # Create the class folder in each subset directory
    for i in range(NUM_SUBSETS):
        subset_class_dir = os.path.join(output_root, f'subset_{i+1}', 'train', class_name)
        os.makedirs(subset_class_dir, exist_ok=True)
    
    # Distribute images into the subset folders
    images_per_subset = math.ceil(len(images) / NUM_SUBSETS)
    print(f"Splitting {len(images)} images into {NUM_SUBSETS} subsets of ~{images_per_subset} images each.")

    for i, image_name in enumerate(images):
        subset_index = i % NUM_SUBSETS
        source_path = os.path.join(class_dir, image_name)
        destination_path = os.path.join(output_root, f'subset_{subset_index+1}', 'train', class_name, image_name)
        shutil.copy(source_path, destination_path)

print("\n--- Dataset splitting complete! ---")
print(f"Your full dataset has been split into {NUM_SUBSETS} subsets inside the '{output_root}' folder.")

