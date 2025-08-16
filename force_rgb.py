import os
from PIL import Image
import sys

# Get the root directory from the command line, or use 'dataset' by default
root_dir = sys.argv[1] if len(sys.argv) > 1 else 'dataset'

if not os.path.isdir(root_dir):
    print(f"Error: Directory '{root_dir}' not found.")
    exit()

print(f"--- Starting RGB Conversion in: {os.path.abspath(root_dir)} ---")
image_count = 0
conversion_count = 0

# Walk through all subdirectories and files
for subdir, dirs, files in os.walk(root_dir):
    for file in files:
        # Process only common image file types
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(subdir, file)
            image_count += 1
            try:
                img = Image.open(image_path)
                # Check if the image is not already in RGB mode
                if img.mode != 'RGB':
                    print(f"Converting {image_path} from {img.mode} to RGB...")
                    # Convert to RGB and save, overwriting the original
                    img = img.convert('RGB')
                    img.save(image_path)
                    conversion_count += 1
            except Exception as e:
                print(f"Could not process {image_path}. Error: {e}")

print("\n--- RGB Conversion Finished ---")
print(f"Processed {image_count} images.")
print(f"Converted {conversion_count} images to RGB format.")
