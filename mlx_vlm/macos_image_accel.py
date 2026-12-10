"""Native RGB image decoding and fused Qwen-VL preprocessing on Apple Silicon."""

import binascii
import ctypes as ct
import hashlib
import logging
import sys
import weakref
from collections import OrderedDict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import mlx.core as mx
import numpy as np
from PIL import Image, __version__ as pillow_version

logger = logging.getLogger(__name__)
_PILLOW_VERTICAL_FIRST = int(pillow_version.split(".", 1)[0]) >= 13


def available():
    return (
        sys.platform == "darwin"
        and mx.metal.is_available()
        and mx.default_device() == mx.Device(mx.gpu)
    )


def encoded_image_bytes(source):
    """Read local or inline encoded images. URL fetching remains in load_image."""
    if isinstance(source, BytesIO):
        return source.getvalue()
    if isinstance(source, str):
        if source.startswith("data:image/"):
            header, separator, data = source.partition(",")
            if separator and header.endswith(";base64"):
                return binascii.a2b_base64(data)
            return None
        if source.startswith(("http://", "https://")):
            return None
    if isinstance(source, (str, Path)):
        try:
            return Path(source).read_bytes()
        except OSError:
            return None
    return None


@lru_cache(maxsize=1)
def _frameworks():
    def framework(name, functions):
        lib = ct.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")
        for function, result, args in functions:
            fn = getattr(lib, function)
            fn.restype = result
            fn.argtypes = args
        return lib

    ptr, size, uint = ct.c_void_p, ct.c_size_t, ct.c_uint32
    cf = framework("CoreFoundation", [
        ("CFDataCreateWithBytesNoCopy", ptr, (ptr, ct.c_char_p, ct.c_long, ptr)),
        ("CFDataGetBytePtr", ptr, (ptr,)),
        ("CFDataGetLength", ct.c_long, (ptr,)),
        ("CFDictionaryGetValue", ptr, (ptr, ptr)),
        ("CFNumberGetValue", ct.c_bool, (ptr, ct.c_long, ptr)),
        ("CFRelease", None, (ptr,)),
    ])
    io = framework("ImageIO", [
        ("CGImageSourceCreateWithData", ptr, (ptr, ptr)),
        ("CGImageSourceGetCount", size, (ptr,)),
        ("CGImageSourceCopyPropertiesAtIndex", ptr, (ptr, size, ptr)),
        ("CGImageSourceCreateImageAtIndex", ptr, (ptr, size, ptr)),
    ])
    cg = framework("CoreGraphics", [
        ("CGImageGetWidth", size, (ptr,)),
        ("CGImageGetHeight", size, (ptr,)),
        ("CGImageGetBitsPerComponent", size, (ptr,)),
        ("CGImageGetBitsPerPixel", size, (ptr,)),
        ("CGImageGetBytesPerRow", size, (ptr,)),
        ("CGImageGetBitmapInfo", uint, (ptr,)),
        ("CGImageGetColorSpace", ptr, (ptr,)),
        ("CGImageGetDataProvider", ptr, (ptr,)),
        ("CGDataProviderCopyData", ptr, (ptr,)),
        ("CGColorSpaceGetModel", ct.c_int, (ptr,)),
        ("CGImageRelease", None, (ptr,)),
    ])
    allocator = ptr.in_dll(cf, "kCFAllocatorNull")
    orientation_key = ptr.in_dll(io, "kCGImagePropertyOrientation")
    return cf, io, cg, allocator, orientation_key


def decode_rgba(data):
    """Decode packed 8-bit RGB(A) from ImageIO and return its EXIF orientation.

    Use the decoded provider directly to preserve straight RGB and avoid
    Quartz drawing, color conversion and alpha premultiplication.
    """
    if not data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        return None
    try:
        cf, io, cg, allocator, orientation_key = _frameworks()
    except (OSError, AttributeError, ValueError):
        return None

    # The Python bytes remain alive through the draw and source release.
    encoded = cf.CFDataCreateWithBytesNoCopy(None, data, len(data), allocator)
    if not encoded:
        return None
    source = io.CGImageSourceCreateWithData(encoded, None)
    cf.CFRelease(encoded)
    if not source:
        return None
    try:
        if io.CGImageSourceGetCount(source) != 1:
            return None
        props = io.CGImageSourceCopyPropertiesAtIndex(source, 0, None)
        orientation = ct.c_int(1)
        if props:
            try:
                value = cf.CFDictionaryGetValue(props, orientation_key)
                if value:
                    cf.CFNumberGetValue(value, 9, ct.byref(orientation))  # C int
            finally:
                cf.CFRelease(props)
        image = io.CGImageSourceCreateImageAtIndex(source, 0, None)
        if not image:
            return None
        try:
            width, height = cg.CGImageGetWidth(image), cg.CGImageGetHeight(image)
            color_space = cg.CGImageGetColorSpace(image)
            bitmap = cg.CGImageGetBitmapInfo(image)
            # Default/big-endian byte order with alpha-last or skip-last.
            rgba_layouts = (3, 5, (4 << 12) | 3, (4 << 12) | 5)
            if (
                not width
                or not height
                or (Image.MAX_IMAGE_PIXELS and width * height > Image.MAX_IMAGE_PIXELS)
                or cg.CGImageGetBitsPerComponent(image) != 8
                or cg.CGImageGetBitsPerPixel(image) != 32
                or cg.CGImageGetBytesPerRow(image) != width * 4
                or bitmap not in rgba_layouts
                or not color_space
                or cg.CGColorSpaceGetModel(color_space) != 1  # RGB
            ):
                return None

            provider = cg.CGImageGetDataProvider(image)
            pixels = cg.CGDataProviderCopyData(provider) if provider else None
            if not pixels:
                return None
            try:
                length = width * height * 4
                address = cf.CFDataGetBytePtr(pixels)
                if not address or cf.CFDataGetLength(pixels) != length:
                    return None
                storage = (ct.c_uint8 * length).from_address(address)
                # NumPy holds the ctypes buffer alive, including through views.
                weakref.finalize(storage, cf.CFRelease, pixels)
                pixels = None
                rgba = np.ctypeslib.as_array(storage).reshape(height, width, 4)
                rgba.setflags(write=False)
                exif = orientation.value
                return rgba, exif if 1 <= exif <= 8 else 1
            finally:
                if pixels is not None:
                    cf.CFRelease(pixels)
        finally:
            cg.CGImageRelease(image)
    finally:
        cf.CFRelease(source)


def _exif_layout(width, height, orientation):
    """Return (height, width, origin, x_stride, y_stride) in packed pixels."""
    flip_x = orientation in (2, 3, 7, 8)
    flip_y = orientation in (3, 4, 6, 7)
    origin = (width - 1 if flip_x else 0) + (height - 1 if flip_y else 0) * width
    x_stride = -1 if flip_x else 1
    y_stride = -width if flip_y else width
    if orientation >= 5:
        return width, height, origin, y_stride, x_stride
    return height, width, origin, x_stride, y_stride


def _resize_vertical_first(height, width, out_h, out_w):
    # Pillow 13 reduces the intermediate height first for these shapes. The
    # first pass rounds and clips to uint8, so the passes cannot be swapped.
    return _PILLOW_VERTICAL_FIRST and height - out_h > max(0, 2 * (width - out_w))


def _bicubic_axis(source, dest):
    """Pillow's normalized, 22-bit fixed-point cubic coefficients and bounds."""
    if source == dest:
        return np.arange(dest, dtype=np.int32), np.full((dest, 1), 1 << 22, np.int32)
    scale = source / dest
    filter_scale = max(scale, 1.0)
    support = 2 * filter_scale
    centers = (np.arange(dest) + 0.5) * scale
    start = np.clip((centers - support + 0.5).astype(np.int32), 0, source)
    end = np.clip((centers + support + 0.5).astype(np.int32), 0, source)
    offsets = start[:, None] + np.arange(int((end - start).max()))
    dist = abs((offsets - centers[:, None] + 0.5) * (1.0 / filter_scale))
    weights = np.where(
        dist < 1,
        ((1.5 * dist - 2.5) * dist) * dist + 1,
        np.where(dist < 2, (((dist - 5) * dist + 8) * dist - 4) * -0.5, 0),
    )
    weights[offsets >= end[:, None]] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    weights *= 1 << 22
    return start, (weights + np.copysign(0.5, weights)).astype(np.int32)


_KERNEL = """
    uint i = thread_position_in_grid.x;
    uint out_h = shape[0], out_w = shape[1];
    if (i >= out_h * out_w) return;
    uint patch_area = PS * PS;
    uint element = i % patch_area;
    uint patch = i / patch_area;
    uint merge_area = MS * MS;
    uint inner = patch % merge_area;
    uint tile = patch / merge_area;
    uint tiles_w = out_w / (PS * MS);
    uint x = ((tile % tiles_w) * MS + inner % MS) * PS + element % PS;
    uint y = ((tile / tiles_w) * MS + inner / MS) * PS + element / PS;
    float3 rgb;
    if (DIRECT) {
        rgb = float3(as_type<uchar4>(rgba[y * out_w + x]).xyz);
    } else {
        int first = VERTICAL_FIRST ? y : x;
        int second = VERTICAL_FIRST ? x : y;
        int first_stride = shape[3], second_stride = shape[4];
        int origin = shape[2] + first_start[first] * first_stride
                              + second_start[second] * second_stride;
        int3 filtered = int3(1 << 21);
        for (int j = 0; j < SECOND_TAPS; ++j) {
            int w_second = second_weights[second * SECOND_TAPS + j];
            if (w_second == 0) continue;
            int base = origin + j * second_stride;
            int3 first_pass = int3(1 << 21);
            for (int k = 0; k < FIRST_TAPS; ++k) {
                int w_first = first_weights[first * FIRST_TAPS + k];
                if (w_first == 0) continue;
                uchar4 pixel = as_type<uchar4>(rgba[base + k * first_stride]);
                first_pass += int3(pixel.xyz) * w_first;
            }
            filtered += clamp(first_pass >> 22, int3(0), int3(255)) * w_second;
        }
        rgb = float3(clamp(filtered >> 22, int3(0), int3(255)));
    }
    // Preserve the processor's FP32 rounding between rescale and subtract.
    float3 scaled = fma(rgb, float3(norm[0]), float3(0.0f));
    float3 centered = scaled - float3(norm[1], norm[2], norm[3]);
    float3 value = centered / float3(norm[4], norm[5], norm[6]);
    uint base = patch * 3 * TPS * patch_area + element;
    for (uint channel = 0; channel < 3; ++channel) {
        for (uint t = 0; t < TPS; ++t) {
            pixels[base + (channel * TPS + t) * patch_area] = T(value[channel]);
        }
    }
"""


@lru_cache(maxsize=1)
def _patchify_kernel():
    return mx.fast.metal_kernel(
        name="qwen_vl_image_patchify",
        input_names=[
            "rgba", "shape", "first_start", "first_weights", "second_start",
            "second_weights", "norm",
        ],
        output_names=["pixels"],
        source=_KERNEL,
    )


def patchify_rgba(
    rgba, orientation, size, patch_size, merge_size, temporal_size,
    rescale, mean, std, *, dtype=mx.float32,
):
    height, width = rgba.shape[:2]
    oriented_h, oriented_w, origin, x_stride, y_stride = _exif_layout(
        width, height, orientation
    )
    out_h, out_w = size
    direct = orientation == 1 and (height, width) == size
    vertical_first = _resize_vertical_first(oriented_h, oriented_w, out_h, out_w)
    if direct:
        # The identity variant does not access any coefficient buffers.
        x_start = y_start = np.zeros(1, dtype=np.int32)
        x_weights = y_weights = x_start.reshape(1, 1)
    else:
        x_start, x_weights = _bicubic_axis(oriented_w, out_w)
        y_start, y_weights = _bicubic_axis(oriented_h, out_h)
    first, second = (x_start, x_weights, x_stride), (y_start, y_weights, y_stride)
    if vertical_first:
        first, second = second, first
    first_start, first_weights, first_stride = first
    second_start, second_weights, second_stride = second
    grid_h, grid_w = out_h // patch_size, out_w // patch_size
    (pixels,) = _patchify_kernel()(
        inputs=[
            mx.array(rgba.view(np.uint32)),
            mx.array([out_h, out_w, origin, first_stride, second_stride]),
            mx.array(first_start),
            mx.array(first_weights),
            mx.array(second_start),
            mx.array(second_weights),
            mx.array([rescale, *mean, *std], dtype=mx.float32),
        ],
        template=[
            ("T", dtype),
            ("PS", patch_size), ("MS", merge_size), ("TPS", temporal_size),
            ("DIRECT", direct),
            ("VERTICAL_FIRST", vertical_first),
            ("FIRST_TAPS", first_weights.shape[1]),
            ("SECOND_TAPS", second_weights.shape[1]),
        ],
        grid=(out_h * out_w, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(grid_h * grid_w, 3 * temporal_size * patch_size**2)],
        output_dtypes=[dtype],
    )
    return pixels, (1, grid_h, grid_w)


class _ImageCache:
    def __init__(self, max_entries=16, max_bytes=256 * 1024**2):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.nbytes = 0
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key]
        return None

    def put(self, key, entry):
        size = entry[0].nbytes
        if size > self.max_bytes or self.max_entries < 1:
            return
        with self.lock:
            previous = self.entries.pop(key, None)
            if previous is not None:
                self.nbytes -= previous[0].nbytes
            while self.entries and (
                len(self.entries) >= self.max_entries or self.nbytes + size > self.max_bytes
            ):
                _, evicted = self.entries.popitem(last=False)
                self.nbytes -= evicted[0].nbytes
            self.entries[key] = entry
            self.nbytes += size


_cache = _ImageCache()


def prepare_encoded_image(data, config, resolve_size, *, dtype=mx.float32):
    """Return evaluated patches so the cache can be shared across request threads."""
    key = (hashlib.sha256(data).digest(), (*config, dtype))
    result = _cache.get(key)
    if result is not None:
        return result
    decoded = decode_rgba(data)
    if decoded is None:
        return None
    rgba, orientation = decoded
    height, width = rgba.shape[:2]
    if orientation >= 5:
        height, width = width, height
    size = resolve_size(height, width)
    patch_size, merge_size, temporal_size, rescale, mean, std = config[:6]
    try:
        result = patchify_rgba(
            rgba, orientation, size, patch_size, merge_size, temporal_size,
            rescale, mean, std, dtype=dtype,
        )
        mx.eval(result[0])
    except RuntimeError as error:
        logger.warning("Metal image preprocessing failed, using PIL: %s", error)
        return None
    _cache.put(key, result)
    return result
