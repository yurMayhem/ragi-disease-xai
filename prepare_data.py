import sys, shutil, random, pathlib, csv
from PIL import Image

src, out = pathlib.Path(sys.argv[1]), pathlib.Path("dataset")
MAP = {}   # later: rename/merge classes, e.g. {"normal": "Healthy"}; None = drop
EXT = (".jpg", ".jpeg", ".png")
SPLITS = ("train", "valid", "val", "test")
counts = {}

def put(f, cls):
    name = MAP.get(cls, cls)
    if name is None: return
    (out / name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, out / name / f.name)
    counts[name] = counts.get(name, 0) + 1

print("Top level of", src, "->", [p.name for p in src.iterdir()][:20])

# Layout A: loose images + _classes.csv (Roboflow multi-class CSV)
for csvf in src.rglob("_classes.csv"):
    with open(csvf, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    head = [h.strip() for h in rows[0]]
    for r in rows[1:]:
        hot = [head[i] for i in range(1, len(head)) if r[i].strip() == "1"]
        f = csvf.parent / r[0].strip()
        if f.exists() and len(hot) == 1:
            put(f, hot[0])

# Layout B: one folder per class inside train / valid / test
for img in src.rglob("*"):
    if img.suffix.lower() in EXT and img.parent.parent.name.lower() in SPLITS:
        put(img, img.parent.name)

print("Class counts:", counts)
if not counts:
    allimgs = [p for p in src.rglob("*") if p.suffix.lower() in EXT]
    print("No classes found. Images anywhere under this path:", len(allimgs))
    for p in allimgs[:5]: print("  e.g.", p)
    print("Files that are not images:", [p.name for p in src.rglob("*") if p.is_file() and p.suffix.lower() not in EXT][:10])
    sys.exit()

pathlib.Path("contact_sheets").mkdir(exist_ok=True)
for c in counts:
    files = random.sample(list((out / c).iterdir()), min(24, counts[c]))
    sheet = Image.new("RGB", (6 * 200, 4 * 200), "white")
    for i, f in enumerate(files):
        sheet.paste(Image.open(f).convert("RGB").resize((200, 200)), ((i % 6) * 200, (i // 6) * 200))
    sheet.save(f"contact_sheets/{c.replace(' ', '_')}.jpg")
print("Done. Open the contact_sheets folder.")