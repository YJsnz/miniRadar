"""OpenCV 图像上的中文字体绘制工具。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


_FONT_CANDIDATES = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
)


@lru_cache(maxsize=32)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate, index in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size, index=index)
            except OSError:
                continue
    return ImageFont.load_default()


def chinese_text_size(text: str, size: int) -> tuple[int, int]:
    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    return (right - left, bottom - top)


def draw_chinese_texts(
    image_bgr: np.ndarray,
    entries: Iterable[tuple[int, int, str, int, tuple[int, int, int], str]],
) -> np.ndarray:
    items = list(entries)
    if not items:
        return image_bgr
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    for x, y, text, size, bgr, anchor in items:
        r, g, b = bgr
        draw.text(
            (int(x), int(y)),
            str(text),
            font=_font(int(size)),
            fill=(int(r), int(g), int(b)),
            anchor=anchor,
        )
    result = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    image_bgr[:] = result
    return image_bgr
