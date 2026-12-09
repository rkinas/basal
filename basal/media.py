"""Images and audio in a request (basal-omni on Gemma 4; `basal-serve --mode eager --media on`).

A request carries its media with the state:

  "media": [{"type": "image" | "audio", "data": "<base64>"}, ...], "detail": "default" | "high" (optional)

The items go where the state text goes, before it, in the order given: the prompt the basal-omni evaluation reads them
with. Images: JPEG, PNG, WebP, GIF, BMP, TIFF, AVIF and HEIF where Pillow reads them (IMAGE_FORMATS, 3.0.5: not
the other formats Pillow knows, such as EPS, which it reads through Ghostscript), single-frame (an animated or
multi-page file is refused; an MPO phone photo is read as its photo), turned as its EXIF orientation says, shrunk to
at most MAX_SIDE px a side, a transparent one composited onto white, then converted to RGB (a 16-bit grey one by
the high byte of each pixel, as Pillow reads 16-bit colour; a 32-bit integer or float one as before when its values
lie in 0..255, a float one in 0..1 scaled by 255, any other stretched from its own value range); "detail" sets the
image's soft tokens (default 280, high 1,120).
Audio: WAV, FLAC, OGG or MP3 (libsndfile; 3.0.5: not its other containers, such as AIFF or AU; no NaN, infinite or
larger than MAX_AMPLITUDE sample) at a sample rate from MIN_RATE to MAX_RATE Hz, mixed to mono and resampled
to 16 kHz (a rate whose ratio to 16 kHz does not reduce to a denominator of at most MAX_DOWN, such as 44,101 Hz, by the
nearest ratio that does: within 0.003 %; the usual rates exactly, as before); at most the model's audio window
(Gemma 4: 750 tokens x 40 ms = 30 s). One request holds at most MAX_ITEMS items of at most MAX_BYTES each; an image
may have at most MAX_PIXELS pixels (decompression bombs are refused before decoding); a clip is read up to the window
(one frame more shows it is longer), and a clip of a model without a known window up to MAX_AUDIO_SAMPLES samples, so
a long clip that compresses well is refused without decoding it whole. Errors are ValueError (HTTP 422).
"""
import base64
import binascii
import io
from fractions import Fraction

MAX_ITEMS = 8
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_SIDE = 4096  # a decoded image is kept at most this long a side (the model's soft tokens need far less)
MAX_AUDIO_SAMPLES = 1 << 26  # decoded samples of one clip, every channel (256 MB of float32; 30 s at 192 kHz x 8 is 46 M)
SAMPLE_RATE = 16000
MIN_RATE, MAX_RATE = 800, 384_000  # Hz: the sample rates taken (a header's rate is not trusted: 0, or 50 MHz)
MAX_DOWN = 16384  # the largest denominator of the resampling ratio: its filter is about 20 x max(up, down) taps (a
# prime rate of 2 MHz, as an exact ratio, built a 320 MB filter for a clip of 1,000 frames; 383,987 Hz, 400 MB)
IMAGE_FORMATS = ("JPEG", "MPO", "PNG", "WEBP", "GIF", "BMP", "TIFF", "AVIF", "HEIF")  # those of them Pillow has
DETAIL = {"default": 280, "high": 1120}
AUDIO_FORMATS = ("WAV", "WAVEX", "FLAC", "OGG", "MP3")  # libsndfile's names (WAVEX: a WAV in its extensible layout)
MAX_AMPLITUDE = 2.0 ** 32  # a larger sample is refused: above any integer PCM sample written as a float (2^31), far
# below where Gemma 4's audio features stop being finite (a sine of amplitude 1e37 overflows them; 1e36 does not)


def kinds_of(config):
    """Media a model's config.json can take: ("image", "audio") for an image and an audio encoder."""
    return tuple(k for k, key in (("image", "vision_config"), ("audio", "audio_config")) if config.get(key))


def audio_window(processor_config):
    """Longest audio clip in seconds (Gemma 4: audio_seq_length tokens of audio_ms_per_token ms), None if unknown."""
    n, ms = processor_config.get("audio_seq_length"), processor_config.get("audio_ms_per_token")
    return n * ms / 1000 if n and ms else None


def detail_tokens(detail):
    if detail not in DETAIL:
        raise ValueError(f'detail must be one of {sorted(DETAIL)}, got {detail!r}')
    return DETAIL[detail]


def _raw(data, n):
    if not isinstance(data, str) or not data:
        raise ValueError(f"media {n}: data must be a base64 string")
    if data[:5].lower() == "data:" and "," in data:  # a data URL: data:<type>;base64,<payload> (any case)
        data = data.split(",", 1)[1]
    data = "".join(data.split())  # MIME-wrapped base64 (every 76 characters), as base64 tools write it
    if "=" not in data and len(data) % 4 in (2, 3):  # URL-safe base64 is often sent without its padding
        data += "=" * (4 - len(data) % 4)
    if len(data) * 3 // 4 - data[-2:].count("=") > MAX_BYTES:
        raise ValueError(f"media {n}: more than {MAX_BYTES // (1024 * 1024)} MB")
    try:  # (the URL-safe alphabet too: standard base64 has no "-" or "_")
        return base64.b64decode(data.replace("-", "+").replace("_", "/"), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"media {n}: data is not valid base64") from None


ANIMATED = {"GIF", "PNG", "WEBP", "TIFF", "AVIF", "HEIF"}  # formats whose second frame means an animation or several pages
TURNS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270", 7: "TRANSVERSE",
         8: "ROTATE_90"}  # EXIF Orientation -> PIL.Image.Transpose, as ImageOps.exif_transpose turns an image


_PNG_META_KEYS = ("exif", "xmp", "XML:com.adobe.xmp", "Raw profile type exif")


def _high_byte(im):
    """A 16-bit grey image (mode I;16*, from PNG or TIFF) -> 8-bit grey: the high byte of each pixel, as Pillow reads
    16-bit colour (convert clips at 255: a 16-bit scan came out white). Its transparent grey value, if any, -> alpha."""
    import numpy as np
    from PIL import Image
    a = np.asarray(im)
    out = Image.fromarray((a >> 8).astype(np.uint8), "L")
    t = im.info.get("transparency")
    if isinstance(t, int):
        out = Image.merge("LA", (out, Image.fromarray(np.where(a == t, 0, 255).astype(np.uint8), "L")))
    for key in _PNG_META_KEYS:
        if key in im.info:
            out.info[key] = im.info[key]
    return out


def _swap_16l(args):
    if args == "RGB;16B":
        return "RGB;16L"
    if isinstance(args, tuple) and args and args[0] == "RGB;16B":
        return ("RGB;16L", *args[1:])
    return args


def _png_trns(im, raw, rawmode):
    """Match PNG tRNS transparency keys in source sample precision before 8-bit conversion for 2-bit/4-bit grey
    (L;2, L;4) and 16-bit RGB (RGB;16B), where Pillow scales or drops low bits before applying tRNS."""
    import numpy as np
    from PIL import Image
    t = im.info.get("transparency")
    if rawmode in ("L;2", "L;4") and isinstance(t, int):
        a = np.asarray(im)
        scale, max_val = (85, 3) if rawmode == "L;2" else (17, 15)
        if 0 <= t <= max_val:
            alpha = np.where(a == t * scale, 0, 255).astype(np.uint8)
        else:
            alpha = np.full(a.shape, 255, dtype=np.uint8)
        out = Image.merge("LA", (im, Image.fromarray(alpha, "L")))
    elif rawmode == "RGB;16B" and isinstance(t, tuple) and len(t) == 3 and all(isinstance(v, int) for v in t):
        hi = np.asarray(im)
        tr, tg, tb = t
        if 0 <= tr <= 65535 and 0 <= tg <= 65535 and 0 <= tb <= 65535:
            im_lo = Image.open(io.BytesIO(raw), formats=["PNG"])
            im_lo.tile = [
                tile._replace(args=_swap_16l(tile.args)) if hasattr(tile, "_replace")
                else (tile[0], tile[1], tile[2], _swap_16l(tile[3]))
                for tile in im_lo.tile
            ]
            lo = np.asarray(im_lo)
            match = (
                (hi[..., 0] == (tr >> 8)) & (hi[..., 1] == (tg >> 8)) & (hi[..., 2] == (tb >> 8))
                & (lo[..., 0] == (tr & 0xFF)) & (lo[..., 1] == (tg & 0xFF)) & (lo[..., 2] == (tb & 0xFF))
            )
            alpha = np.where(match, 0, 255).astype(np.uint8)
        else:
            alpha = np.full(hi.shape[:2], 255, dtype=np.uint8)
        out = Image.merge("RGBA", (*im.split(), Image.fromarray(alpha, "L")))
    else:
        return im
    for key in _PNG_META_KEYS:
        if key in im.info:
            out.info[key] = im.info[key]
    return out


def _ranged(im, n, lo, hi):
    """A 32-bit integer or float image (mode I or F, from TIFF), whose values convert clips to 0..255, by the range
    [lo, hi] of its values as decoded (before thumbnail, so Lanczos cannot overshoot extreme float32 edges to +-inf):
    one within 0..255 is returned as it is (converted as before, pixel for pixel); a float one within 0..1 -> 8-bit
    grey, scaled by 255 (it came out black); any other -> [lo, hi] stretched to 0..255 (one over 0..65535 came out
    white). Non-finite pixels -> ValueError."""
    import math

    import numpy as np
    from PIL import Image
    a = np.asarray(im)
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(a).all() and math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"media {n}: an image with NaN or infinite pixel values")
    if im.mode == "F" and 0 <= lo and hi <= 1:
        return Image.fromarray(np.clip(np.rint(a.astype(np.float64) * 255.0), 0, 255).astype(np.uint8), "L")
    if (0 <= lo and hi <= 255) or hi <= lo:  # (one value everywhere: as before too)
        return im
    scale = 255.0 / (hi - lo)
    return Image.fromarray(np.clip(np.rint((a.astype(np.float64) - lo) * scale), 0, 255).astype(np.uint8), "L")


def _image(raw, n):
    import struct

    from PIL import Image, UnidentifiedImageError
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    Image.init()  # (the format plugins, HEIF's too when pillow-heif registered it)
    try:
        im = Image.open(io.BytesIO(raw), formats=[f for f in IMAGE_FORMATS if f in Image.OPEN])
        w, h = im.size
        if w * h > MAX_PIXELS:
            raise ValueError(f"media {n}: {w}x{h} pixels, more than {MAX_PIXELS:,}")
        if im.format in ANIMATED and getattr(im, "is_animated", False):  # not MPO: a phone photo (Ultra HDR, depth)
            # (is_animated looks for a second frame; n_frames would walk every frame of a GIF)
            raise ValueError(f"media {n}: an animated or multi-page {im.format} image; send a single frame")
        png_rawmode = im.png.im_rawmode if im.format == "PNG" and getattr(im, "png", None) is not None else None
        if im.mode.startswith("I;16"):  # (before thumbnail, which does not take I;16)
            im = _high_byte(im)
        elif png_rawmode in ("L;2", "L;4", "RGB;16B") and "transparency" in im.info:
            im = _png_trns(im, raw, png_rawmode)
        alpha = im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in im.info
        if alpha or im.mode == "P":  # a palette image is resized by nearest neighbour; do it in colour
            if im.mode == "La":  # Pillow converts premultiplied grey via LA, not directly to RGBA
                im = im.convert("LA")
            to = "RGBA" if alpha else "RGB"
            im = im if im.mode == to else im.convert(to)  # (convert copies, even to the same mode)
        if im.mode in ("I", "F"):  # before thumbnail: Lanczos on extreme float32 step edges can overshoot to +-inf
            im = _ranged(im, n, *im.getextrema())
        im.thumbnail((MAX_SIDE, MAX_SIDE))  # first, while the image is large: 8 x 50 MP held 1.1 GB RGB per request
        # A phone photo is stored sideways with an Orientation tag (a TIFF's own, Pillow applies as it loads): turned
        # as ImageOps.exif_transpose turns it, without rewriting the EXIF, where a damaged one raised struct.error
        im.load()  # (first, as exif_transpose: a TIFF not loaded yet would be turned twice)
        turn = TURNS.get(im.getexif().get(0x0112))
        if turn is not None:
            im = im.transpose(Image.Transpose[turn])
        if alpha:  # onto white, not onto black
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im.convert("RGBA"))
        return im.convert("RGB")
    except UnidentifiedImageError:
        raise ValueError(f"media {n}: not a readable image (one of JPEG, PNG, WebP, GIF, BMP, TIFF, AVIF or "
                         "HEIF)") from None
    except (Image.DecompressionBombError, OSError, SyntaxError, NotImplementedError, struct.error,
            OverflowError) as e:  # (a decoder's own refusal; a damaged EXIF or TIFF directory)
        raise ValueError(f"media {n}: not a readable image ({type(e).__name__})") from None


def _audio_magic(raw):
    """Whether the bytes begin as WAV, FLAC, OGG or MP3, or with the ID3 tag libsndfile skips: libsndfile reads many
    more containers (AIFF, AU, CAF, NIST, ...), and only these four reach its parsers."""
    return ((raw[:4] in (b"RIFF", b"RIFX") and raw[8:12] == b"WAVE") or raw[:4] in (b"fLaC", b"OggS")
            or raw[:3] == b"ID3" or (len(raw) > 1 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0))  # (an MPEG frame)


def _audio(raw, n, max_seconds):
    import numpy as np
    import soundfile as sf
    if not _audio_magic(raw):
        raise ValueError(f"media {n}: not readable audio (WAV, FLAC, OGG or MP3)")
    chunks, got, bad_sample = [], 0, False
    limit = window = None
    try:
        with sf.SoundFile(io.BytesIO(raw)) as f:
            sr, channels, frames, fmt = f.samplerate, f.channels, f.frames, f.format
            # Validate container, sample rate and channel count BEFORE allocating or reading any frames, and read in
            # bounded chunks so a tiny file whose header declares a huge length cannot pre-allocate hundreds of MB.
            if fmt in AUDIO_FORMATS and MIN_RATE <= sr <= MAX_RATE and channels >= 1:
                limit = MAX_AUDIO_SAMPLES // channels  # the most frames of MAX_AUDIO_SAMPLES samples
                window = int((max_seconds + 1e-6) * sr) if max_seconds else None  # the most frames in the window
                keep = limit if window is None else min(limit, window)
                # one frame more shows the clip is longer; bounded ~1 MB chunk per libsndfile read
                step = max(1, min(65536, (1 << 18) // channels))
                while got <= keep:
                    part = f.read(min(step, keep + 1 - got), dtype="float32", always_2d=True)
                    if part.shape[0] == 0:
                        break
                    if not (-MAX_AMPLITUDE <= float(part.min()) and float(part.max()) <= MAX_AMPLITUDE):
                        bad_sample = True
                    chunks.append(part.mean(axis=1))
                    got += part.shape[0]
    except (RuntimeError, TypeError, ValueError) as e:  # soundfile's LibsndfileError is a RuntimeError
        raise ValueError(f"media {n}: not readable audio (WAV, FLAC, OGG or MP3; {type(e).__name__})") from None
    if fmt not in AUDIO_FORMATS:
        raise ValueError(f"media {n}: {fmt} audio; send WAV, FLAC, OGG or MP3")
    if not MIN_RATE <= sr <= MAX_RATE:  # (before any division or filter by it)
        raise ValueError(f"media {n}: a sample rate of {sr} Hz; send audio at {MIN_RATE:,} to {MAX_RATE:,} Hz")
    if channels < 1:
        raise ValueError(f"media {n}: invalid channel count {channels}")
    if got == 0:
        raise ValueError(f"media {n}: empty audio")
    seconds = max(got, frames if frames > 0 else 0) / sr  # (the header's length when the read stopped early)
    if window is not None and got > window:
        raise ValueError(f"media {n}: {seconds:.1f} s of audio, more than the model's {max_seconds:g} s")
    if got > limit:
        raise ValueError(f"media {n}: {seconds:.1f} s of audio in {channels} channels, more than "
                         f"{MAX_AUDIO_SAMPLES:,} samples")
    if bad_sample:  # (NaN: both NaN) a NaN spread through the resampling and into the model's audio features
        raise ValueError(f"media {n}: audio with NaN, infinite or larger than 2^32 samples (float audio is -1..1)")
    x = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        ratio = Fraction(SAMPLE_RATE, int(sr)).limit_denominator(MAX_DOWN)  # (exact for the usual rates: 16000 /
        x = resample_poly(x, ratio.numerator, ratio.denominator)  # 44100 = 160 / 441)
    return np.ascontiguousarray(x, dtype=np.float32)


def decode(entries, kinds, max_audio_seconds=None):
    """The request's "media" -> (images, audio arrays, the type of every item in order). kinds: what the model takes."""
    if not isinstance(entries, list) or not entries:
        raise ValueError('media must be a non-empty list of {"type": "image" | "audio", "data": "<base64>"}')
    if len(entries) > MAX_ITEMS:
        raise ValueError(f"{len(entries)} media items, at most {MAX_ITEMS} per request")
    images, audio, order = [], [], []
    for n, m in enumerate(entries):
        t = m.get("type") if isinstance(m, dict) else None
        if t not in ("image", "audio"):
            raise ValueError(f'media {n}: type must be "image" or "audio"')
        if t not in kinds:
            raise ValueError(f"media {n}: this model does not take {t} (it takes: {', '.join(kinds) or 'no media'})")
        raw = _raw(m.get("data"), n)
        if t == "image":
            images.append(_image(raw, n))
        else:
            audio.append(_audio(raw, n, max_audio_seconds))
        order.append(t)
    return images, audio, order
