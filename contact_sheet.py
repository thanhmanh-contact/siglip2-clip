"""Ghép 50 ảnh kèm ID vào một tấm để gán nhãn."""
from PIL import Image, ImageDraw, ImageOps
from retrieval import PATHS

sheet = Image.new("RGB", (5 * 300, ((len(PATHS) + 4) // 5) * 320), "white")
draw = ImageDraw.Draw(sheet)
for i, p in enumerate(PATHS):
    x, y = i % 5 * 300, i // 5 * 320
    sheet.paste(ImageOps.pad(Image.open(p).convert("RGB"), (300, 300), color="white"), (x, y))
    draw.text((x + 5, y + 305), p.stem, fill="black")
sheet.save("contact_sheet.jpg")
