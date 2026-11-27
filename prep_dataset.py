"""Resize screenshots to 224x224 JPEG, copy OCR text, assign anonymous IDs.
Reads the original dataset (read-only). Writes only inside ./prep_local and ./data_resized.tar.
mapping_private.csv (original file names) stays on this computer and is NOT put in the tar."""
import os, csv, sys, tarfile, hashlib, datetime
from PIL import Image
ROOT = os.path.join("..", "Dataset")
CLASSES = {"gambling": ("gambling-20251218T124038Z-3-001", 1), "non_gambling": ("non_gambling-20251218T124041Z-3-001", 0)}
OUT = "prep_local"
rows, priv = [], []
for cls, (folder, label) in CLASSES.items():
    img_dir = os.path.join(ROOT, folder, cls, "images"); txt_dir = os.path.join(ROOT, folder, cls, "texts")
    names = sorted(f[:-4] for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    for i, base in enumerate(names, 1):
        pid = ("g" if label else "c") + f"{i:04d}"
        im = Image.open(os.path.join(img_dir, base + ".png")).convert("RGB")
        w, h = im.size
        im.resize((224, 224), Image.BILINEAR).save(os.path.join(OUT, pid + ".jpg"), quality=95)
        tp = os.path.join(txt_dir, base + ".txt")
        with open(tp, "rb") as fh: raw = fh.read()
        with open(os.path.join(OUT, pid + ".txt"), "wb") as fh: fh.write(raw)
        mt = datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(img_dir, base + ".png")), datetime.timezone.utc).strftime("%Y-%m-%d")
        rows.append([pid, label, w, h, len(raw), mt])
        priv.append([pid, label, cls, base])
with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["id", "label_gambling", "orig_w", "orig_h", "txt_bytes", "png_mtime_utc"]); wr.writerows(rows)
with open("mapping_private.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.writer(fh); wr.writerow(["id", "label_gambling", "class_folder", "original_name"]); wr.writerows(priv)
with tarfile.open("data_resized.tar", "w") as tf:
    for f in sorted(os.listdir(OUT)): tf.add(os.path.join(OUT, f), arcname=f)
print("done", len(rows), "pages;", sum(r[1] for r in rows), "gambling;", len(rows) - sum(r[1] for r in rows), "clean")
