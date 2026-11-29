import io

import numpy as np
from PIL import Image

FEATURES = [
    f"{channel} {stat}"
    for channel in "RGB"
    for stat in ["mean", "std"] + [f"hist bin {i}" for i in range(8)]
] + ["gray vertical difference", "gray horizontal difference"]


def features(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
    result = []
    for channel in rgb.transpose(2, 0, 1):
        result.extend([channel.mean(), channel.std()])
        result.extend(np.histogram(channel, bins=8, range=(0, 1), density=True)[0])
    gray = rgb.mean(axis=2)
    return result + [np.abs(np.diff(gray, axis=axis)).mean() for axis in (0, 1)]
