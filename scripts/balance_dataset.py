"""Balance the 3-class training dataset to a 1:1:1 ratio via random undersampling."""

import os
import random

TARGET_DIRS = [
    "./train/Recycle",
    "./train/Compost",
    "./train/Landfill",
]
RANDOM_SEED = 441


def balance_datasets():
    print("Starting class balancing via random undersampling...")

    counts = {}
    for directory in TARGET_DIRS:
        if os.path.exists(directory):
            files = [
                f
                for f in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, f))
            ]
            counts[directory] = len(files)
        else:
            print(f"Error: Directory '{directory}' not found. Run prepare_kaggle_dataset.py first.")
            return

    min_count = min(counts.values())
    print(f"Initial class counts: {counts}")
    print(f"Target balanced count per class: {min_count}\n")

    total_removed = 0
    for directory, count in counts.items():
        if count > min_count:
            files = sorted(
                f
                for f in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, f))
            )
            random.seed(RANDOM_SEED)
            random.shuffle(files)

            files_to_remove = files[min_count:]
            for fname in files_to_remove:
                os.remove(os.path.join(directory, fname))

            removed_num = len(files_to_remove)
            total_removed += removed_num
            print(f"Undersampled {directory}: removed {removed_num} images -> {min_count} remaining.")
        else:
            print(f"{directory}: already at minimum class count ({min_count}), no images removed.")

    print("=" * 50)
    print(f"Balancing complete. Total excess images removed: {total_removed}")
    print(f"Final balanced dataset size: {min_count * len(TARGET_DIRS)} images ({min_count} per class).")


if __name__ == "__main__":
    balance_datasets()
