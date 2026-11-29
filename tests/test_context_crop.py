import numpy as np
from PIL import Image

from stainid.imaging.core_images import context_crop


def test_context_crop_tracks_inner_sampling_window():
    image = Image.fromarray(np.zeros((200, 300, 3), dtype=np.uint8))
    rgb, inner = context_crop(image, 50, 60, 100, 80, 20)
    assert rgb.shape == (120, 140, 3)
    assert inner == (slice(20, 100), slice(20, 120))
