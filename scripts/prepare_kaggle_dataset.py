"""Prepare and map the Kaggle Garbage Classification dataset to UIUC waste categories."""

import os
import shutil
import zipfile

ZIP_FILE_NAME = "archive.zip"
EXTRACT_DIR = "./raw_kaggle_data"

TARGET_DIRS = {
    "Recycle": "./train/Recycle",
    "Compost": "./train/Compost",
    "Landfill": "./train/Landfill",
}

# Mapping from raw Kaggle class folders to UIUC 3-class taxonomy.
# Glass and batteries are excluded (mapped to None) because they are not accepted
# in standard UIUC campus recycling or compost streams.
LABEL_MAP = {
    # Recyclable materials
    "cardboard": "Recycle",
    "paper": "Recycle",
    "metal": "Recycle",
    "plastic": "Recycle",
    # Compostable organic waste
    "biological": "Compost",
    # Landfill waste
    "trash": "Landfill",
    "clothes": "Landfill",
    "shoes": "Landfill",
    # Excluded categories under UIUC campus sorting rules
    "battery": None,
    "brown-glass": None,
    "green-glass": None,
    "white-glass": None,
}


def prepare_kaggle_dataset():
    print("Starting Kaggle dataset extraction and UIUC label mapping...")

    if os.path.exists(ZIP_FILE_NAME):
        print(f"Extracting {ZIP_FILE_NAME} into {EXTRACT_DIR}...")
        with zipfile.ZipFile(ZIP_FILE_NAME, "r") as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
    else:
        print(f"Error: Archive '{ZIP_FILE_NAME}' not found in the current directory.")
        return

    for dir_path in TARGET_DIRS.values():
        os.makedirs(dir_path, exist_ok=True)
        print(f"Prepared target directory: {dir_path}")

    # Locate the inner dataset folder created by Kaggle archive extraction
    base_search_dir = EXTRACT_DIR
    for root, dirs, _ in os.walk(EXTRACT_DIR):
        if "garbage_classification" in dirs:
            base_search_dir = os.path.join(root, "garbage_classification")
            break

    total_moved = 0
    total_discarded = 0

    for original_category in sorted(os.listdir(base_search_dir)):
        category_path = os.path.join(base_search_dir, original_category)
        if not os.path.isdir(category_path):
            continue

        target_category = LABEL_MAP.get(original_category)
        images = [
            f
            for f in os.listdir(category_path)
            if os.path.isfile(os.path.join(category_path, f))
        ]

        if target_category is None:
            print(f"Excluded category (UIUC policy): {original_category} ({len(images)} images)")
            total_discarded += len(images)
            continue

        target_dir = TARGET_DIRS[target_category]
        for img in images:
            src_img_path = os.path.join(category_path, img)
            dst_img_path = os.path.join(target_dir, f"{original_category}_{img}")
            shutil.copy2(src_img_path, dst_img_path)
            total_moved += 1

        print(f"Mapped {len(images)} images: [{original_category}] -> [{target_category}]")

    print("=" * 50)
    print(f"Dataset preparation complete.")
    print(f"Total valid training images copied: {total_moved}")
    print(f"Total excluded images discarded:    {total_discarded}")


if __name__ == "__main__":
    prepare_kaggle_dataset()
