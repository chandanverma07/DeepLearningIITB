from pathlib import Path
import random
import shutil

# 1. Configuration: change these paths to match your local machine.
SOURCE_DIR = Path(r"D:\Vehicle_Classification\raw_data")
OUTPUT_DIR = Path(r"D:\Vehicle_Classification\dataset")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset(source_dir, output_dir):
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source folder not found: {source_dir}")
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("Keep the output folder outside the raw data folder.")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new folder to avoid mixing splits.")

    rng = random.Random(SEED)
    classes = sorted(p for p in source_dir.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if len(classes) < 2:
        raise ValueError("Expected at least two class folders directly inside the source folder.")

    # 2. Plan a reproducible, class-wise split before copying files.
    plan = {}
    for class_dir in classes:
        images = sorted(p for p in class_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        rng.shuffle(images)
        n_train = round(len(images) * TRAIN_RATIO)
        n_val = round(len(images) * VAL_RATIO)
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:]
        }
        if any(not files for files in splits.values()):
            raise ValueError(f"Not enough images in class '{class_dir.name}' for all three splits.")
        plan[class_dir.name] = splits

    # 3. Create split/class folders and copy original images.
    totals = dict.fromkeys(("train", "val", "test"), 0)
    print(f"{'Class':<20}{'Train':>8}{'Val':>8}{'Test':>8}{'Total':>8}")
    print('-' * 52)
    for class_name, splits in plan.items():
        for split, images in splits.items():
            destination = output_dir / split / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for image in images:
                shutil.copy2(image, destination / image.name)
            totals[split] += len(images)
        counts = [len(splits[s]) for s in totals]
        print(f"{class_name:<20}{counts[0]:>8}{counts[1]:>8}{counts[2]:>8}{sum(counts):>8}")
    print('-' * 52)
    print(f"{'TOTAL':<20}{totals['train']:>8}{totals['val']:>8}{totals['test']:>8}{sum(totals.values()):>8}")
    print(f"\nDataset created at: {output_dir}")


if __name__ == "__main__":
    split_dataset(SOURCE_DIR, OUTPUT_DIR)
