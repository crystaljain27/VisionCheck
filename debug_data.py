import os
from PIL import Image

train_dir = 'dataset/train'
class_folders = os.listdir(train_dir)
corrupted_files = []

print("--- Starting Data Integrity Check ---")

for class_folder in class_folders:
    # Ignore hidden files like .DS_Store
    if class_folder.startswith('.'):
        continue
        
    folder_path = os.path.join(train_dir, class_folder)
    if not os.path.isdir(folder_path):
        continue
    
    print(f"\nChecking folder: {class_folder}")
    image_files = os.listdir(folder_path)
    
    for image_file in image_files:
        if image_file.startswith('.'):
            continue
            
        image_path = os.path.join(folder_path, image_file)
        
        try:
            # Try to open the image and load its data
            img = Image.open(image_path)
            img.load()
            
            # Optional: Check for very small files (e.g., less than 1KB)
            if os.path.getsize(image_path) < 1024:
                print(f"  [WARNING] Small file size: {image_path}")

        except Exception as e:
            # If any error occurs, it's likely a corrupted file
            print(f"  [CORRUPTED] Failed to load image: {image_path}")
            print(f"    Error: {e}")
            corrupted_files.append(image_path)

print("\n--- Data Integrity Check Finished ---")
if corrupted_files:
    print("\nFound the following corrupted files:")
    for f in corrupted_files:
        print(f)
else:
    print("\nNo corrupted image files were found.")

