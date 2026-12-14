import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024-excerpt.tgz"
DATA_DIR = Path("data")
ARCHIVE_PATH = DATA_DIR / "mathwriting-2024-excerpt.tgz"
EXTRACT_DIR = DATA_DIR / "excerpt"


def main():
    print(f"Project: MathamateX | Python: {sys.version.split()[0]}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE_PATH.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, ARCHIVE_PATH)
        print(f"Saved to {ARCHIVE_PATH} ({ARCHIVE_PATH.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"Archive already exists: {ARCHIVE_PATH}")

    if not EXTRACT_DIR.exists():
        print(f"Extracting to {EXTRACT_DIR} ...")
        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
            tar.extractall(EXTRACT_DIR)
        print("Extraction complete.")
    else:
        print(f"Already extracted at {EXTRACT_DIR}")

    inkml_files = sorted(EXTRACT_DIR.rglob("*.inkml"))
    print(f"\nTotal .inkml files found: {len(inkml_files)}")

    counts = {}
    for p in inkml_files:
        rel_parent = str(p.parent.relative_to(EXTRACT_DIR))
        counts[rel_parent] = counts.get(rel_parent, 0) + 1
    for folder, count in sorted(counts.items()):
        print(f"  {folder}: {count} files")

    if inkml_files:
        sample = inkml_files[0]
        print(f"\n--- Sample file: {sample} (first 35 lines) ---")
        with open(sample, "r", encoding="utf-8", errors="replace") as f:
            for i in range(35):
                line = f.readline()
                if not line:
                    break
                print(f"{i+1:02d}: {line.rstrip()}")


if __name__ == "__main__":
    main()