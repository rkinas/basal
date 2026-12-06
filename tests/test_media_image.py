"""How an image of a request is decoded (basal/media.py _image): transparency, the EXIF orientation, animated and
multi-page files, and the largest side kept."""
import base64
import io

import pytest

pytest.importorskip("PIL")  # pillow is in the [media] extra, not in [test]
from PIL import Image, ImageDraw

from basal import media


def png(im, fmt="PNG", **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def contrast(im):
    lo, hi = im.convert("L").getextrema()
    return hi - lo


def test_black_on_a_transparent_png_stays_visible():
    a = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    ImageDraw.Draw(a).rectangle([8, 8, 40, 24], fill=(0, 0, 0, 255))
    assert contrast(media._image(png(a), 0)) > 100


def test_black_on_a_transparent_grey_png_stays_visible():
    la = Image.new("LA", (64, 32), (0, 0))
    ImageDraw.Draw(la).rectangle([8, 8, 40, 24], fill=(0, 255))
    assert contrast(media._image(png(la), 0)) > 100


def test_opaque_pixels_are_unchanged():
    assert media._image(png(Image.new("RGB", (8, 8), (10, 200, 30))), 0).getpixel((3, 3)) == (10, 200, 30)
    assert media._image(png(Image.new("RGBA", (8, 8), (0, 0, 0, 255))), 0).getpixel((3, 3)) == (0, 0, 0)


def jpeg(size, orientation=None):
    im = Image.new("RGB", size, (255, 255, 255))
    im.paste((255, 0, 0), (0, 0, size[0] // 4, size[1] // 2))  # red block at the top left of the STORED pixels
    b = io.BytesIO()
    exif = im.getexif()
    if orientation:
        exif[0x0112] = orientation
    im.save(b, "JPEG", quality=95, exif=exif.tobytes() if orientation else b"")
    return b.getvalue()


def red(px):
    return px[0] > 200 and px[1] < 80


def test_exif_rotation_is_applied():
    out = media._image(jpeg((40, 20), 6), 0)
    assert out.size == (20, 40) and red(out.getpixel((out.size[0] - 2, 2)))


def test_exif_upside_down_is_applied():
    out = media._image(jpeg((40, 20), 3), 0)
    assert red(out.getpixel((out.size[0] - 2, out.size[1] - 2)))


@pytest.mark.parametrize("orientation", [None, 1])
def test_no_exif_or_normal_orientation_is_unchanged(orientation):
    out = media._image(jpeg((40, 20), orientation), 0)
    assert out.size == (40, 20) and red(out.getpixel((2, 2)))


def frames(fmt, n):
    ims = [Image.new("RGB", (16, 16), c) for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255)][:n]]
    b = io.BytesIO()
    ims[0].save(b, fmt, save_all=True, append_images=ims[1:], duration=100, loop=0)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["GIF", "TIFF", "PNG", "WEBP"])
def test_an_animated_or_multi_page_image_is_refused(fmt):
    with pytest.raises(ValueError, match="frame"):
        media._image(frames(fmt, 3), 0)


@pytest.mark.parametrize("fmt", ["GIF", "TIFF", "PNG"])
def test_a_single_frame_image_is_accepted(fmt):
    assert media._image(frames(fmt, 1), 0).size == (16, 16)


def test_a_phone_photo_stored_as_mpo_is_accepted_as_its_first_frame():
    """MPO (Ultra HDR gain map, depth map, burst) keeps several frames in one JPEG file; frame 0 is the photo."""
    a, b = Image.new("RGB", (16, 16), (200, 0, 0)), Image.new("RGB", (8, 8), (0, 0, 200))
    buf = io.BytesIO()
    a.save(buf, "MPO", save_all=True, append_images=[b])
    assert Image.open(io.BytesIO(buf.getvalue())).n_frames == 2  # the file really has two frames
    im = media._image(buf.getvalue(), 0)
    assert im.size == (16, 16) and im.getpixel((0, 0))[0] > 150


def b64_png(w, h):
    b = io.BytesIO()
    Image.new("RGB", (w, h), (30, 60, 90)).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


@pytest.mark.parametrize("w, h", [(6000, 300), (300, 6000)])
def test_a_decoded_image_is_at_most_4096_a_side(w, h):
    (im,), _, _ = media.decode([{"type": "image", "data": b64_png(w, h)}], ("image",))
    assert max(im.size) == 4096 and abs(im.size[0] / im.size[1] / (w / h) - 1) < 0.05


def test_a_transparent_image_is_shrunk_before_it_is_composited(monkeypatch):
    """The peak is the large copies: alpha_composite must see the 4096 px image, not the 6000 px one."""
    sizes = []
    real = Image.alpha_composite
    monkeypatch.setattr(Image, "alpha_composite", lambda a, b: sizes.append(a.size) or real(a, b))
    buf = io.BytesIO()
    Image.new("RGBA", (6000, 300), (255, 0, 0, 128)).save(buf, "PNG")
    im = media._image(buf.getvalue(), 0)
    assert sizes and max(max(s) for s in sizes) <= 4096 and im.size[0] == 4096 and im.mode == "RGB"


def test_a_palette_image_with_transparency_still_lands_on_white():
    p = Image.new("P", (8, 8), 0)
    p.putpalette([0, 0, 0] + [0] * 765)
    buf = io.BytesIO()
    p.save(buf, "PNG", transparency=0)
    assert media._image(buf.getvalue(), 0).getpixel((0, 0)) == (255, 255, 255)


def test_a_small_image_keeps_its_size():
    (im,), _, _ = media.decode([{"type": "image", "data": b64_png(640, 480)}], ("image",))
    assert im.size == (640, 480)


def gradient16(w=256, h=8):
    import numpy as np
    return np.tile(np.linspace(0, 65535, w).round().astype(np.uint16), (h, 1))


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_a_16_bit_grey_image_keeps_its_gradient(fmt):
    """Pillow opens a 16-bit grey PNG or TIFF as mode I;16, and convert("RGB") clipped it at 255: a gradient came out
    white (mean 254). Each pixel is now read by its high byte, as Pillow reads 16-bit colour."""
    import numpy as np
    g = gradient16()
    out = np.asarray(media._image(png(Image.fromarray(g), fmt), 0))
    assert out.shape == (8, 256, 3) and (out == (g >> 8).astype(np.uint8)[..., None]).all()
    assert abs(out.mean() - 127.5) < 1


def test_a_16_bit_grey_image_larger_than_the_side_limit_is_shrunk():
    """thumbnail does not take mode I;16 ("image has wrong mode"): the image is read as 8-bit first."""
    import numpy as np
    big = np.zeros((4, media.MAX_SIDE + 100), np.uint16) + 40000
    out = media._image(png(Image.fromarray(big)), 0)
    assert out.size[0] == media.MAX_SIDE and out.getpixel((7, 1)) == (40000 >> 8,) * 3


def test_a_16_bit_grey_image_with_a_transparent_value_lands_on_white():
    import numpy as np
    g = np.array([[0, 30000], [65535, 1000]], np.uint16)
    out = media._image(png(Image.fromarray(g), transparency=30000), 0)
    assert [out.getpixel(p) for p in ((0, 0), (1, 0), (0, 1), (1, 1))] == [(0,) * 3, (255,) * 3, (255,) * 3, (3,) * 3]


def _tiff_grey(a):
    import numpy as np
    return np.asarray(media._image(png(Image.fromarray(a), "TIFF"), 0))


@pytest.mark.parametrize("values", [[0.0, 0.3, 12.7, 128.5, 200.25, 254.6, 255.0], [1.5, 100.0, 7.49], [0, 3, 128, 255],
                                    [17, 17, 40]])
def test_a_float_or_32_bit_image_within_0_to_255_keeps_its_old_pixels(values):
    """A 32-bit integer or float TIFF whose values lie in 0..255 displayed correctly before: the same pixels now."""
    import numpy as np
    a = np.tile(np.array(values, dtype=np.float32 if isinstance(values[0], float) else np.int32), (4, 8))
    raw = png(Image.fromarray(a), "TIFF")
    assert Image.open(io.BytesIO(raw)).mode == ("F" if a.dtype == np.float32 else "I")
    assert media._image(raw, 0).tobytes() == Image.open(io.BytesIO(raw)).convert("RGB").tobytes()



@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_a_wide_float_or_32_bit_image_within_0_to_255_keeps_its_old_pixels_after_shrinking(dtype):
    """The range is read before thumbnail: its filter overshoots 0..255 (to about -22..273 here), which must not make
    the image look out of range and be stretched."""
    import numpy as np
    a = (np.random.default_rng(3).random((30, media.MAX_SIDE + 904)) * 255).astype(dtype)
    raw = png(Image.fromarray(a), "TIFF")
    ref = Image.open(io.BytesIO(raw))
    ref.thumbnail((media.MAX_SIDE, media.MAX_SIDE))
    assert media._image(raw, 0).tobytes() == ref.convert("RGB").tobytes()

def test_a_0_to_1_float_image_is_scaled_by_255():
    """A float TIFF in 0..1 came out black. Its values are scaled by 255, not stretched: 0..0.5 stays 0..128."""
    import numpy as np
    out = _tiff_grey(np.tile(np.linspace(0, 1, 256, dtype=np.float32), (4, 1)))
    assert (out[..., 0] == np.arange(256)).all() and (out[..., 0] == out[..., 2]).all()
    half = np.tile(np.array([0.0, 0.25, 0.5], dtype=np.float32), (4, 1))
    assert _tiff_grey(half)[0, :, 0].tolist() == [0, 64, 128]


def test_a_float_or_32_bit_image_outside_both_ranges_is_stretched_from_its_own_range():
    """A 32-bit integer TIFF over 0..65535 came out white, one with negative values or a float depth map clipped. Only
    then is the image's own [min, max] stretched to 0..255."""
    import numpy as np
    i = np.tile(np.arange(-1000, 1000 * 255, 1000, dtype=np.int32)[:256], (4, 1))
    assert (_tiff_grey(i)[..., 0] == np.arange(256)).all()
    wide = np.tile(np.array([0, 32768, 65535], dtype=np.int32), (4, 1))
    assert _tiff_grey(wide)[0, :, 0].tolist() == [0, 128, 255]
    depth = np.tile(np.array([-5.0, 17.5, 40.0], dtype=np.float32), (4, 1))
    assert _tiff_grey(depth)[0, :, 0].tolist() == [0, 128, 255]


def test_a_float_image_with_nan_pixels_is_refused():
    import numpy as np
    f = np.ones((4, 4), np.float32)
    f[1, 2] = np.nan
    with pytest.raises(ValueError, match="media 0: an image with NaN or infinite pixel values"):
        media._image(png(Image.fromarray(f), "TIFF"), 0)


@pytest.mark.parametrize("mode,fmt", [("L", "PNG"), ("RGB", "PNG"), ("1", "PNG"), ("L", "TIFF"), ("RGB", "TIFF"),
                                      ("CMYK", "TIFF"), ("CMYK", "JPEG"), ("RGB", "JPEG"), ("RGB", "BMP")])
def test_an_8_bit_image_is_converted_as_before(mode, fmt):
    """The 16-bit and float paths leave 8-bit images alone: convert("RGB") of the decoded file, pixel for pixel."""
    import numpy as np
    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 256, (24, 40, 3), dtype=np.uint8))
    raw = png(rgb.convert(mode), fmt)
    assert media._image(raw, 0).tobytes() == Image.open(io.BytesIO(raw)).convert("RGB").tobytes()


def tiff_turned(mode, orientation=6):
    """A 40 x 20 TIFF in `mode`, dark block at the top left of the STORED pixels, with an EXIF Orientation tag (a TIFF
    keeps it among its own tags)."""
    import numpy as np
    a = np.full((20, 40), 230, np.uint8)
    a[:10, :10] = 20
    im = Image.fromarray(a)
    im = {"P": lambda: im.convert("RGB").convert("P"), "LA": lambda: im.convert("LA"),
          "I;16": lambda: Image.fromarray(a.astype(np.uint16) * 257), "F": lambda: Image.fromarray(a.astype(np.float32)),
          "L": lambda: im, "RGB": lambda: im.convert("RGB")}[mode]()
    b = io.BytesIO()
    im.save(b, "TIFF", tiffinfo={0x0112: orientation})
    return b.getvalue()


@pytest.mark.parametrize("mode", ["P", "LA", "I;16", "F", "L", "RGB"])
def test_a_tiffs_orientation_is_applied_in_every_mode(mode):
    """The orientation was read after convert: a converted TIFF copy has no TIFF tags, so a palette, LA, 16-bit or
    float TIFF came out sideways. It is read when the file is opened."""
    raw = tiff_turned(mode)
    assert Image.open(io.BytesIO(raw)).mode == mode
    out = media._image(raw, 0)
    assert out.size == (20, 40)
    assert out.convert("L").getpixel((out.size[0] - 2, 2)) < 80 and out.convert("L").getpixel((2, 2)) > 150



def test_the_media_extra_needs_a_pillow_that_turns_a_tiff_as_it_loads():
    """basal/media.py converts a palette, LA, 16-bit or float TIFF before it reads the orientation; the orientation
    survives because Pillow turns a TIFF as it loads it (TiffImageFile.load_end). The test above passes on Pillow 12.2,
    12.3 and 13.0, so the media and test extras require 12.2 or later."""
    import re
    from pathlib import Path

    import PIL
    text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    for extra in ("media", "test"):
        assert '"pillow>=12.2"' in re.search(rf"^{extra} = \[(.*?)\]", text, re.S | re.M).group(1), extra
    assert tuple(int(v) for v in PIL.__version__.split(".")[:2]) >= (12, 2)

def test_a_damaged_exif_is_not_a_server_error():
    """exif_transpose rewrote the EXIF after turning the image, and a tag of the wrong type raised struct.error (not a
    ValueError: no 422). The image is turned without rewriting it."""
    ex = Image.Exif()
    ex[0x0112] = 6
    ex[0x010F] = "maker"
    blob = bytearray(ex.tobytes())
    i = blob.index(b"\x01\x0f\x00\x02")  # tag 0x010F (Make), type ASCII (Pillow writes big-endian EXIF)
    blob[i + 1] = 0x02  # -> tag 0x0102 (BitsPerSample, a number) holding text
    raw = jpeg_exif(bytes(blob))
    out = media._image(raw, 0)
    assert out.size == (20, 40) and red(out.getpixel((out.size[0] - 2, 2)))


def jpeg_exif(exif):
    im = Image.new("RGB", (40, 20), (255, 255, 255))
    im.paste((255, 0, 0), (0, 0, 10, 10))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=95, exif=exif)
    return b.getvalue()
