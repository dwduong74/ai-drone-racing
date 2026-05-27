"""Quick exploration of the AU-DR dataset structure."""
import os, sys
from pathlib import Path

root = Path("data/AU-DR")
if not root.exists():
    print("AU-DR not extracted yet!")
    sys.exit(1)

# Walk top 3 levels
for dirpath, dirs, files in os.walk(root):
    depth = dirpath.replace(str(root), '').count(os.sep)
    if depth > 2:
        dirs.clear()
        continue
    indent = "  " * depth
    print(f"{indent}{Path(dirpath).name}/  ({len(files)} files)")
    # show file extensions summary
    exts = {}
    for f in files:
        ext = Path(f).suffix.lower()
        exts[ext] = exts.get(ext, 0) + 1
    for ext, cnt in sorted(exts.items()):
        print(f"{indent}  [{ext}: {cnt}]")
    # show first few files
    for f in sorted(files)[:5]:
        print(f"{indent}  -> {f}")
    if len(files) > 5:
        print(f"{indent}  ... (+{len(files)-5} more)")

# Read a sample label if found
print("\n--- Searching for label/annotation files ---")
for ext in ['.txt', '.csv', '.json', '.yaml', '.npy', '.mat']:
    found = list(root.rglob(f"*{ext}"))[:3]
    if found:
        print(f"{ext}: {len(list(root.rglob(f'*{ext}')))} files, first: {found[0]}")
        if ext in ['.txt', '.csv']:
            with open(found[0]) as f:
                lines = f.readlines()[:10]
            print(f"  Content preview:\n  {'  '.join(lines[:5])}")
