import os
import random
import shutil

# ==== PATHS (CHANGE IF NEEDED) ====
base_dataset = "mask_dataset"
source_images = os.path.join(base_dataset, "images", "train")
source_labels = os.path.join(base_dataset, "labels", "train")


train_img_dir = os.path.join(base_dataset, "images/train")
val_img_dir = os.path.join(base_dataset, "images/val")
train_lbl_dir = os.path.join(base_dataset, "labels/train")
val_lbl_dir = os.path.join(base_dataset, "labels/val")

os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(train_lbl_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

# Collect all labeled image paths
image_label_pairs = []

for class_folder in ["with_mask", "without_mask"]:
    img_folder = os.path.join(source_images, class_folder)

    for file in os.listdir(img_folder):
        if file.lower().endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(img_folder, file)

            # Labels are directly inside labels/train, not class folders
            label_file = os.path.splitext(file)[0] + ".txt"
            lbl_path = os.path.join(source_labels, label_file)

            if os.path.exists(lbl_path):
                image_label_pairs.append((img_path, lbl_path))


print(f"Total labeled images found: {len(image_label_pairs)}")

# Shuffle and split
random.shuffle(image_label_pairs)
split_index = int(0.8 * len(image_label_pairs))

train_data = image_label_pairs[:split_index]
val_data = image_label_pairs[split_index:]

def move_files(data, img_dest, lbl_dest, copy_label=True):
    for img_path, lbl_path in data:
        shutil.copy(img_path, os.path.join(img_dest, os.path.basename(img_path)))
        
        # Only copy label if it's going to a different folder (val)
        if copy_label:
            shutil.copy(lbl_path, os.path.join(lbl_dest, os.path.basename(lbl_path)))

# Training labels already in labels/train, so don't copy again
move_files(train_data, train_img_dir, train_lbl_dir, copy_label=False)

# Validation needs both images and labels copied
move_files(val_data, val_img_dir, val_lbl_dir, copy_label=True)


print(f"Training images: {len(train_data)}")
print(f"Validation images: {len(val_data)}")
print("Dataset prepared successfully!")
