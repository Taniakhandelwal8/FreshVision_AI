import re
import shutil
import zipfile
from pathlib import Path

archive = Path(r"C:\Users\HP\.cache\kagglehub\datasets\ulnnproject\food-freshness-dataset\1.archive")
destination = Path(r"C:\Users\HP\Desktop\FreshVision_AI\data\processed\selected")

selected = {
    "apple": "Apple",
    "banana": "Banana",
    "bellpepper": "Bellpepper",
    "carrot": "Carrot",
    "cucumber": "Cucumber",
    "mango": "Mango",
    "orange": "Orange",
    "potato": "Potato",
    "strawberry": "Strawberry",
    "tomato": "Tomato",
}

aliases = {
    "capsicum": "bellpepper",
    "capciscum": "bellpepper",
}

extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
counts = {name: 0 for name in selected.values()}

print("Extracting Rotten images...")

with zipfile.ZipFile(archive, "r") as z:
    for info in z.infolist():
        if info.is_dir():
            continue

        parts = info.filename.replace("\\", "/").split("/")

        if len(parts) < 4 or parts[0] != "Dataset" or parts[1] != "Rotten":
            continue

        source_folder = parts[2]
        filename = Path(parts[-1]).name

        if not filename or Path(filename).suffix.lower() not in extensions:
            continue

        if not source_folder.startswith("Rotten"):
            continue

        produce = source_folder[len("Rotten"):]
        key = re.sub(r"[^a-z]", "", produce.lower())
        key = aliases.get(key, key)

        if key not in selected:
            continue

        produce_name = selected[key]
        output_folder = destination / f"Rotten_{produce_name}"
        output_folder.mkdir(parents=True, exist_ok=True)

        output_file = output_folder / filename

        if output_file.exists():
            output_file = output_folder / f"{source_folder}__{filename}"

        if output_file.exists():
            continue

        with z.open(info) as source, open(output_file, "wb") as target:
            shutil.copyfileobj(source, target)

        counts[produce_name] += 1

        total = sum(counts.values())
        if total % 500 == 0:
            print(f"Copied {total} Rotten images...")

print("\nRotten extraction completed.")
for name, count in counts.items():
    folder = destination / f"Rotten_{name}"
    existing = sum(1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in extensions)
    print(f"Rotten_{name}: {existing} images ({count} newly copied)")
