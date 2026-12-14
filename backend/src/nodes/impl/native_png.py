"""Lossless delivery of native OpenComic results, with or without a pixel consumer."""

from __future__ import annotations

import struct
import threading
import weakref
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_HEADER = struct.Struct(">I4s")
_RGB8 = struct.Struct(">IIBBBBB")
_images: dict[int, tuple[weakref.ReferenceType[np.ndarray], bytes]] = {}
_lock = threading.Lock()
MAX_RESULT = 256 * 1024**2


def write_input_png(path: Path, image: np.ndarray) -> None:
    """Write normalized BGR(A) or gray as RGB8 for the private OpenComic worker."""
    h, w = image.shape[:2]
    # An uncompressed, short-lived PNG benefits from no filtering. Stream
    # strips so the RGB conversion and DEFLATE buffers stay small on long pages.
    strip = max(1, (1024 * 1024) // (3 * w + 1))
    rows = np.empty((min(h, strip), 3 * w + 1), np.uint8)
    rows[:, 0] = 0
    rgb = rows[:, 1:].reshape(len(rows), w, 3)
    gray = image.ndim == 2 or image.shape[2] == 1
    conversion = cv2.COLOR_GRAY2RGB if gray else cv2.COLOR_BGR2RGB
    encoder = zlib.compressobj(level=0)
    with path.open("wb") as file:

        def chunk(kind: bytes, data: bytes):
            file.write(_HEADER.pack(len(data), kind))
            file.write(data)
            file.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))))

        file.write(_SIGNATURE)
        chunk(b"IHDR", _RGB8.pack(w, h, 8, 2, 0, 0, 0))
        for y in range(0, h, strip):
            # Image inputs are normalized and non-negative. OpenCV can scale
            # and round directly into bytes without a page-sized float copy.
            pixels = cv2.convertScaleAbs(image[y : y + strip], alpha=255)
            n = len(pixels)
            cv2.cvtColor(pixels, conversion, dst=rgb[:n])
            block = encoder.compress(rows[:n].data)
            if block:
                chunk(b"IDAT", block)
        chunk(b"IDAT", encoder.flush())
        chunk(b"IEND", b"")


@dataclass(frozen=True)
class NativePng:
    """A completed RGB8 image from the private Vulkan worker."""

    width: int
    height: int
    data: bytes

    @staticmethod
    def from_worker(data: bytes, width: int, height: int) -> NativePng | None:
        if len(data) > MAX_RESULT or not _matches_srgb_png(
            data, width, height, verify_crc=True
        ):
            return None
        return NativePng(width, height, data)


def _matches_srgb_png(
    data: bytes, width: int, height: int, *, verify_crc: bool = False
) -> bool:
    if (
        len(data) < 33
        or not data.startswith(_SIGNATURE)
        or _HEADER.unpack_from(data, 8) != (13, b"IHDR")
        or _RGB8.unpack_from(data, 16) != (width, height, 8, 2, 0, 0, 0)
    ):
        return False

    # The legacy bridge emits untagged opaque RGB8. Accept equivalent sRGB
    # PNGs and reject chunks that can change how browsers display the pixels.
    view = memoryview(data)
    if verify_crc and zlib.crc32(view[12:29]) != struct.unpack_from(">I", data, 29)[0]:
        return False
    offset = 33
    srgb = gamma = pixels = False
    while offset + 12 <= len(data):
        size, kind = _HEADER.unpack_from(data, offset)
        start = offset + 8
        offset += size + 12
        if offset > len(data):
            return False
        if (
            verify_crc
            and zlib.crc32(view[start - 4 : offset - 4])
            != struct.unpack_from(">I", data, offset - 4)[0]
        ):
            return False
        if kind == b"IDAT":
            pixels |= size > 0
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
