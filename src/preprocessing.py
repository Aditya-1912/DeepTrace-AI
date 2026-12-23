import random
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms as T

MAX_BYTES = 12_000_000
MAX_PIXELS = 20_000_000
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def decode(data):
    if isinstance(data, (Path, str)):
        if Path(data).stat().st_size > MAX_BYTES:
            raise ValueError("Image exceeds 12 MB")
        data = Path(data).read_bytes()
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Select a nonempty image up to 12 MB.")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as im:
            if (
                im.width * im.height > MAX_PIXELS
                or max(im.size) > 12000
                or min(im.size) < 32
                or getattr(im, "is_animated", False)
            ):
                raise ValueError(
                    "Use one still image, at least 32 px per side, up to 20 MP and 12,000 px per side."
                )
            im.verify()
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as raw:
            img = ImageOps.exif_transpose(raw)
            if "A" in img.getbands() or "transparency" in img.info:
                rgba = img.convert("RGBA")
                img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), rgba)
            return img.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError) as e:
        raise ValueError("Unreadable or damaged image. Use JPEG, PNG or WebP.") from e


def jpeg(img, quality):
    buf = BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(BytesIO(buf.getvalue())).convert("RGB")


def artifacts(img):
    if random.random() < 0.25:
        img = jpeg(img, random.randint(75, 96))
    if random.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
    return img


def transform(size=224, train=False):
    ops = [T.Resize((size, size), antialias=True)]
    if train:
        ops.extend(
            [
                T.RandomHorizontalFlip(),
                T.RandomRotation(8, interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=0.12, contrast=0.12),
                artifacts,
            ]
        )
    return T.Compose([*ops, T.ToTensor(), T.Normalize(MEAN, STD)])
