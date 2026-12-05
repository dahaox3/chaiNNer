"""Keep an encoded result for the lifetime of its exact, read-only RGB image."""

from __future__ import annotations

import struct
import threading
import weakref

import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_HEADER = struct.Struct(">I4s")
_RGB8 = struct.Struct(">IIBBBBB")
_images: dict[int, tuple[weakref.ReferenceType[np.ndarray], bytes]] = {}
_lock = threading.Lock()


def _matches_srgb_png(data: bytes, width: int, height: int) -> bool:
    if (
        len(data) < 33
        or not data.startswith(_SIGNATURE)
        or _HEADER.unpack_from(data, 8) != (13, b"IHDR")
        or _RGB8.unpack_from(data, 16) != (width, height, 8, 2, 0, 0, 0)
    ):
        return False

    # The legacy bridge emits untagged opaque RGB8. Accept equivalent sRGB
    # PNGs and reject chunks that can change how browsers display the pixels.
    offset = 33
    srgb = gamma = pixels = False
    while offset + 12 <= len(data):
        size, kind = _HEADER.unpack_from(data, offset)
        start = offset + 8
        offset += size + 12
        if offset > len(data):
            return False
        if kind == b"IDAT":
            pixels = True
        elif kind == b"sRGB" and size == 1 and data[start] <= 3 and not srgb:
            srgb = True
        elif (
            kind == b"gAMA"
            and size == 4
            and data[start : start + 4] == b"\x00\x00\xb1\x8f"
            and not gamma
        ):
            gamma = True
        elif kind == b"pHYs" and size == 9:
            continue
        elif kind == b"IEND":
            return pixels and size == 0 and offset == len(data) and (srgb or not gamma)
        else:
            return False
    return False


def remember_native_png(image: np.ndarray, data: bytes) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.flags.writeable:
        return
    if not _matches_srgb_png(data, image.shape[1], image.shape[0]):
        return
    key = id(image)

    def forget(ref: weakref.ReferenceType[np.ndarray]) -> None:
        with _lock:
            entry = _images.get(key)
            if entry is not None and entry[0] is ref:
                del _images[key]

    with _lock:
        _images[key] = weakref.ref(image, forget), data


def get_native_png(image: np.ndarray) -> bytes | None:
    if image.flags.writeable:
        return None
    with _lock:
        entry = _images.get(id(image))
        if entry is None or entry[0]() is not image:
            return None
        data = entry[1]
    # Shape and dtype can be reassigned even on a read-only NumPy array.
    if image.ndim != 3 or image.dtype != np.float32 or image.shape[2] != 3:
        return None
    if struct.unpack_from(">II", data, 16) != (image.shape[1], image.shape[0]):
        return None
    return data if image.flags.c_contiguous else None
