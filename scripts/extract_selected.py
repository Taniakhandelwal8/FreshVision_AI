import re
import shutil
import zipfile
from pathlib import Path

archive = Path(
    r"C:\Users\HP\.cache\kagglehub\datasets\ulnnproject\food-freshness-dataset\1.archive"
)

destination = Path(
    r"C:\Users\HP\Desktop\FreshVision_AI\data\processed\selected"
)

# The 10 selected produce types for the project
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

# Different spellings referring to Bell Pepper
aliases = {
    "capciscum": "bellpepper",
    "capsicum": "bellpepper",
    "bellpepper": "bellpepper",
}

image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

if not archive.is_file():
    raise FileNotFoundError(f"Dataset archive not found: {archive}")

destination.mkdir(parents=True, exist_ok=True)

copied = 0
skipped = 0
eligible = 0

print("Starting dataset extraction...")

with zipfile.ZipFile(archive, "r") as z:
    for info in z.infolist():
        if info.is_dir():
            continue

        parts = info.filename.replace("\\", "/").split("/")

        if len(parts) < 4 or parts[0] != "Dataset":
            continue

        condition = parts[1].lower()

        if condition not in ("fresh", "rotten"):
            continue

        source_folder = parts[2]
        filename = Path(parts[-1]).name

        if not filename or filename.startswith("."):
            continue

        if Path(filename).suffix.lower() not in image_extensions:
            continue

        prefix = "Fresh" if condition == "fresh" else "Rotten"

        if not source_folder.startswith(prefix):
            continue

        produce = source_folder[len(prefix):]
        key = re.sub(r"[^a-z]", "", produce.lower())
        key = aliases.get(key, key)

        if key not in selected:
            continue

        produce_name = selected[key]
        class_name = f"{prefix}_{produce_name}"
        output_folder = destination / class_name
        output_folder.mkdir(parents=True, exist_ok=True)

        output_file = output_folder / filename

        # Preserve existing files and avoid filename collisions.
        if output_file.exists():
            output_file = output_folder / f"{source_folder}__{filename}"

        if output_file.exists():
            skipped += 1
            continue

        eligible += 1

        with z.open(info) as source, open(output_file, "wb") as target:
            shutil.copyfileobj(source, target)

        copied += 1

        if copied % 500 == 0:
            print(f"Copied {copied} new images...")

print("\nExtraction finished.")
print(f"New images copied: {copied}")
print(f"Existing/colliding files skipped: {skipped}")
print("\nImage counts by class:")

for class_folder in sorted(destination.iterdir()):
    if class_folder.is_dir():
        count = sum(
            1 for f in class_folder.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        )
        print(f"{class_folder.name}: {count}")

print(f"\nDestination: {destination}")
