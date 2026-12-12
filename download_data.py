"""Lấy 50 ảnh COCO val2017 (5 nhóm x 10 ảnh), ghi nguồn vào data/sources.csv."""
import csv, io, json, random, urllib.request, zipfile
from pathlib import Path

URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ZIP = Path("annotations.zip")  # ~240 MB, tải một lần, không cần nộp

if not ZIP.exists():
    urllib.request.urlretrieve(URL, "annotations.part")
    Path("annotations.part").rename(ZIP)
with zipfile.ZipFile(ZIP) as z:
    meta = json.load(io.TextIOWrapper(z.open("annotations/instances_val2017.json"), "utf-8"))

licenses = {l["id"]: l for l in meta["licenses"]}
GROUPS = {
    "dong_vat": ["dog", "cat", "horse", "bird"],
    "xe_co": ["bicycle", "car", "bus", "airplane"],
    "do_an": ["pizza", "sandwich", "banana", "cake"],
    "the_thao": ["sports ball", "skateboard", "surfboard", "tennis racket"],
    "trong_nha": ["bed", "couch", "toilet", "tv"],
}
cat_id = {c["name"]: c["id"] for c in meta["categories"]}
images = sorted(meta["images"], key=lambda m: m["id"])
rng, used, picked = random.Random(42), set(), []
for names in GROUPS.values():
    ids = {cat_id[n] for n in names}
    found = {a["image_id"] for a in meta["annotations"] if a["category_id"] in ids}
    group = rng.sample([m for m in images if m["id"] in found - used], 10)
    used.update(m["id"] for m in group)
    picked += group
Path("data/images").mkdir(parents=True, exist_ok=True)

with open("data/sources.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "filename", "coco_url", "flickr_url", "license", "license_url"])
    for i, m in enumerate(picked, 1):
        image_id = f"img{i:02d}"
        urllib.request.urlretrieve(m["coco_url"], f"data/images/{image_id}.jpg")
        lic = licenses[m["license"]]
        w.writerow([image_id, f"{image_id}.jpg", m["coco_url"], m.get("flickr_url", ""),
                    lic["name"], lic["url"]])
        print(image_id, "xong")
