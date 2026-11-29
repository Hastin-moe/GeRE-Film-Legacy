import numpy as np
from PIL import Image

WRITTEN = []


def load_image_oiio(filename):
    im = Image.open(filename)
    a = np.asarray(im).astype(np.float64)
    return a / (65535.0 if a.max() > 255 else 255.0)


def save_image_oiio(filename, image_data, bit_depth=16, *, color_space=None, cctf_encoding=True):
    a = np.clip(image_data, 0, 1)
    if str(filename).lower().endswith((".tif", ".tiff")):
        Image.fromarray((a[..., 0] * 65535).astype(np.uint16)).save(filename)   # 替身：只为了产生文件
    else:
        Image.fromarray((a * 255).astype(np.uint8)).save(filename, "JPEG")
    WRITTEN.append(str(filename))


def read_image_metadata(filename):
    return None


def write_image_metadata(filename, source_metadata=None, *, saving_color_space=None, saving_cctf_encoding=True):
    pass
