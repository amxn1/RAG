import os
import pathlib
import zipfile
import shutil

print("==================================================")
print("Kaggle Package Cleaner & Zipper")
print("==================================================")

root_dir = pathlib.Path("c:/RAG")
output_zip = root_dir / "RAG_Kaggle_Clean.zip"

# Clean unnecessary temporary/cache files
print("\n[1/3] Deleting unnecessary temporary files...")

unnecessary_patterns = [
    "server.log",
    "server.err",
    "server.out",
    "RAG_Kaggle_Clean.zip"
]

for pat in unnecessary_patterns:
    f = root_dir / pat
    if f.exists():
        try:
            f.unlink()
            print(f"  - Deleted file: {pat}")
        except Exception as e:
            print(f"  - Could not delete {pat}: {e}")

# Delete __pycache__ directories
for pycache in root_dir.rglob("__pycache__"):
    if "venv" not in pycache.parts:
        try:
            shutil.rmtree(pycache)
            print(f"  - Removed cache dir: {pycache.relative_to(root_dir)}")
        except Exception as e:
            print(f"  - Error removing {pycache}: {e}")

print("\n[2/3] Creating RAG_Kaggle_Clean.zip...")

# Directories / file prefixes to exclude from zip
exclude_dirs = {"venv", ".git", "__pycache__", ".idea", ".vscode"}
exclude_files = {"server.log", "server.err", "server.out", "RAG_Kaggle_Clean.zip", "prepare_kaggle_zip.py"}

included_files = []
total_bytes = 0

with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in root_dir.rglob("*"):
        if file.is_file():
            # Check exclusions
            parts = file.relative_to(root_dir).parts
            if any(p in exclude_dirs for p in parts):
                continue
            if file.name in exclude_files:
                continue

            rel_path = file.relative_to(root_dir)
            zipf.write(file, rel_path)
            included_files.append(rel_path)
            total_bytes += file.stat().st_size

zip_size_mb = output_zip.stat().st_size / (1024 * 1024)
uncompressed_mb = total_bytes / (1024 * 1024)

print("\n[3/3] Zip Creation Complete!")
print(f"  - Zip File Path: {output_zip}")
print(f"  - Zip File Size: {zip_size_mb:.2f} MB (Compressed)")
print(f"  - Total Content: {uncompressed_mb:.2f} MB ({len(included_files)} files included)")

print("\nIncluded Key Components:")
components = set([p.parts[0] if len(p.parts) > 1 else p.name for p in included_files])
for comp in sorted(components):
    print(f"  ✓ {comp}")
