"""Create the application's original, multi-resolution Windows icon."""
from pathlib import Path
from PIL import Image, ImageDraw


def create_icon(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, 248, 248), radius=52, fill="#163c3b")
    draw.rounded_rectangle((48, 58, 208, 198), radius=15, fill="#e5f2eb")
    draw.polygon([(72, 167), (115, 114), (145, 144), (175, 101), (191, 167)], fill="#368a70")
    draw.ellipse((78, 81, 100, 103), fill="#dab26a")
    draw.line([(39, 37), (39, 207), (216, 207)], fill="#f0c779", width=13)
    draw.line([(69, 39), (215, 39), (215, 177)], fill="#f0c779", width=13)
    image.save(destination, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    create_icon(Path(__file__).resolve().parents[1] / "assets" / "app.ico")
