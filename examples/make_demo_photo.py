"""Draw a deterministic synthetic wall image for the app's upload smoke test."""

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path(__file__).with_name("demo_wall.png")
    image = Image.new("RGB", (640, 480), (219, 213, 203))
    draw = ImageDraw.Draw(image)
    draw.line(
        [(145, 347), (190, 315), (222, 287), (257, 264), (293, 235),
         (330, 205), (352, 189), (381, 157), (422, 132), (461, 105)],
        fill=(52, 48, 46),
        width=5,
    )
    image.save(output)
    print(output)


if __name__ == "__main__":
    main()
