import numpy as np
from PIL import Image


def resize_for_preview(image, max_size):
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    s = max_size / max(h, w)
    chans = [np.asarray(Image.fromarray(image[..., c].astype(np.float32)).resize((int(w * s), int(h * s)))) for c in range(3)]
    return np.stack(chans, -1)
