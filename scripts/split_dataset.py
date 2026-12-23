import argparse
import csv
import random
import shutil
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/processed/selected")
    parser.add_argument("--output", default="data/processed/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)

    if not source.exists():
        raise SystemExit(f"Dataset not found: {source}")

    if output.exists() and any(output.iterdir()):
        raise SystemExit(
            f"Output folder is not empty: {output}. "
            "Choose a new output folder before running again."
        )

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rng = random.Random(args.seed)
    manifest = []
    totals = {"train": 0, "validation": 0, "test": 0}

    classes = sorted(p for p in source.iterdir() if p.is_dir())

    for class_dir in classes:
        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        rng.shuffle(images)

        n = len(images)
        train_end = int(n * 0.70)
        val_end = train_end + int(n * 0.15)

        assignments = {
            "train": images[:train_end],
            "validation": images[train_end:val_end],
            "test": images[val_end:]
        }

        for split, files in assignments.items():
            target = output / split / class_dir.name
            target.mkdir(parents=True, exist_ok=True)

            for image in files:
                shutil.copy2(image, target / image.name)
                manifest.append([split, class_dir.name, image.name])
                totals[split] += 1

        print(
            f"{class_dir.name}: "
            f"train={len(assignments['train'])}, "
            f"validation={len(assignments['validation'])}, "
            f"test={len(assignments['test'])}"
        )

    output.mkdir(parents=True, exist_ok=True)
    with (output / "split_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class_name", "filename"])
        writer.writerows(manifest)

    print("\nDataset splitting complete!")
    print("Training images:", totals["train"])
    print("Validation images:", totals["validation"])
    print("Testing images:", totals["test"])
    print("Total copied:", sum(totals.values()))
    print("Output:", output.resolve())

if __name__ == "__main__":
    main()
