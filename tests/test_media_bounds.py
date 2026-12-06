"""Media work is bounded and off the event loop: an audio clip is read up to the model's window (a long clip that
compresses well, such as silence in FLAC, is refused without decoding it whole), a clip of a model without a known
window up to MAX_AUDIO_SAMPLES; images and audio are decoded in a worker thread, and the engine's media calls run in a
thread of their own, so requests waiting for media never hold the threads text batches need."""
import asyncio
import base64
import io
import threading

import pytest
from test_media import MediaServer, png, wav

from basal import media


def flac_silence(seconds, sr=16000, channels=2):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    sf.write(buf, np.zeros((int(seconds * sr), channels), dtype="float32"), sr, format="FLAC")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def frames_read(monkeypatch):
    sf = pytest.importorskip("soundfile")
    got, read = [], sf.SoundFile.read

    def spy(self, *a, **kw):
        out = read(self, *a, **kw)
        got.append(len(out))
        return out
    monkeypatch.setattr(sf.SoundFile, "read", spy)
    return got


def test_a_long_clip_is_refused_after_reading_at_most_the_window(frames_read):
    data = flac_silence(120)
    assert len(data) < 200_000                                       # 120 s of silence: a small request
    with pytest.raises(ValueError, match="120.0 s of audio, more than the model's 30 s"):
        media.decode([{"type": "audio", "data": data}], ("audio",), 30.0)
    assert max(frames_read) <= 30 * 16000 + 1


def test_a_clip_at_the_window_is_read_whole(frames_read):
    _, (x,), _ = media.decode([{"type": "audio", "data": flac_silence(30)}], ("audio",), 30.0)
    assert len(x) == 30 * media.SAMPLE_RATE


def test_without_a_window_a_clip_is_capped_in_samples(monkeypatch, frames_read):
    monkeypatch.setattr(media, "MAX_AUDIO_SAMPLES", 2 * 16000 * 2)    # 2 s of 16 kHz stereo
    with pytest.raises(ValueError, match="more than 64,000 samples"):
        media.decode([{"type": "audio", "data": flac_silence(3)}], ("audio",), None)
    assert max(frames_read) <= 16001 * 2
    _, (x,), _ = media.decode([{"type": "audio", "data": flac_silence(1.5)}], ("audio",), None)
    assert len(x) == 24000


def test_media_is_decoded_and_read_off_the_event_loop():
    srv = MediaServer([0.8, 0.2])
    threads = {}
    decode = srv.media_of

    def media_of(body, pol):
        threads["decode"] = threading.current_thread().name
        return decode(body, pol)
    srv.media_of = media_of
    run = srv.backend.run_media

    def run_media(*a, **kw):
        threads["engine"] = threading.current_thread().name
        return run(*a, **kw)
    srv.backend.run_media = run_media
    body = {"state": "", "lang": "pl", "media": [{"type": "image", "data": png()}, {"type": "audio", "data": wav()}],
            "questions": {"q": {"type": "noul", "instructions": "Czy?"}}}
    asyncio.run(srv._run(body))
    main = threading.main_thread().name
    assert threads["decode"] != main and threads["engine"].startswith("basal-media")


# -- a header's sample rate, and the image formats an untrusted request may reach (3.0.5) -----------------------------
def wav_at(rate, frames=1000):
    """A WAV of `frames` frames whose header says `rate` Hz (libsndfile writes any rate a header holds)."""
    import struct
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    buf = io.BytesIO()
    sf.write(buf, (np.arange(frames) % 50 / 50).astype("float32"), 16000, format="WAV", subtype="PCM_16")
    raw = bytearray(buf.getvalue())
    struct.pack_into("<II", raw, 24, rate, rate * 2)  # (the fmt chunk: sample rate, byte rate)
    return bytes(raw)


@pytest.mark.parametrize("rate", [999_983, 2_000_003, 50_000_003, 384_001, 799, 1])
def test_a_sample_rate_outside_800_to_384000_hz_is_refused_before_resampling(rate, monkeypatch):
    """A 2 KB WAV whose header said 999,983 Hz (a prime) cost about a second and a GB in resample_poly's filter (2 MHz:
    2 GB); a rate outside 800..384,000 Hz is refused (HTTP 422) before anything divides or filters by it."""
    import scipy.signal
    monkeypatch.setattr(scipy.signal, "resample_poly", lambda *a, **k: pytest.fail("resampled"))
    with pytest.raises(ValueError, match=f"a sample rate of {rate} Hz; send audio at 800 to 384,000 Hz"):
        media._audio(wav_at(rate), 0, 30.0)


@pytest.mark.parametrize("rate", [8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000, 192000])
def test_the_usual_rates_are_resampled_exactly_as_before(rate):
    from math import gcd

    from scipy.signal import resample_poly
    sf = pytest.importorskip("soundfile")
    raw = wav_at(rate, frames=rate // 10)
    x = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)[0].mean(axis=1)
    g = gcd(rate, 16000)
    want = resample_poly(x, 16000 // g, rate // g).astype("float32")
    assert media._audio(raw, 0, 30.0).tobytes() == want.tobytes()


@pytest.mark.parametrize("rate", [383_987, 44_101, 303_849, 801])
def test_an_odd_rate_is_resampled_with_a_bounded_filter(rate, monkeypatch):
    """A rate whose exact ratio to 16 kHz has a large denominator (a prime: 383,987 Hz built a 400 MB filter for a
    clip of 1,000 frames) is resampled by the nearest ratio with a denominator of at most MAX_DOWN, within 0.003 %."""
    import scipy.signal
    seen, real = [], scipy.signal.resample_poly

    def spy(x, up, down, **kw):
        seen.append((up, down))
        return real(x, up, down, **kw)
    monkeypatch.setattr(scipy.signal, "resample_poly", spy)
    out = media._audio(wav_at(rate), 0, 30.0)
    (up, down), = seen
    assert down <= media.MAX_DOWN and up <= 16000 * 2 and abs(up / down / (16000 / rate) - 1) < 3e-5
    assert out.dtype.name == "float32" and len(out) > 0


def _saved(fmt, **kw):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGBA" if fmt == "DDS" else "RGB", (8, 8), (10, 20, 30, 255) if fmt == "DDS" else (10, 20, 30)).save(
        buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["EPS", "DDS", "ICNS", "PCX", "SGI", "TGA"])
def test_image_formats_beyond_the_listed_ones_are_refused(fmt, monkeypatch):
    """Pillow opened every format it knows: EPS through Ghostscript (a subprocess on untrusted input), and a DDS of an
    unsupported pixel format raised NotImplementedError (HTTP 500). Only the listed photo formats are opened."""
    import subprocess
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a subprocess was started"))
    monkeypatch.setattr(subprocess, "check_call", lambda *a, **k: pytest.fail("a subprocess was started"))
    try:
        raw = _saved(fmt)
    except (OSError, KeyError, ValueError) as e:  # (a Pillow without that writer)
        pytest.skip(f"Pillow cannot write {fmt} here: {e}")
    with pytest.raises(ValueError, match="not a readable image \\(one of JPEG, PNG"):
        media._image(raw, 0)


def test_a_decoders_not_implemented_error_is_a_422(monkeypatch):
    from PIL import Image
    raw = _saved("PNG")
    Image.init()  # (first: a format plugin builds an image when it is imported, which the patched load would refuse)

    def unsupported(self):
        raise NotImplementedError("Unimplemented pixel format")
    monkeypatch.setattr(Image.Image, "load", unsupported)
    with pytest.raises(ValueError, match="not a readable image \\(NotImplementedError\\)"):
        media._image(raw, 0)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"])
def test_the_listed_image_formats_are_read(fmt):
    assert media._image(_saved(fmt), 0).size == (8, 8)


def _clip(fmt, subtype=None, x=None, sr=16000):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    x = (np.sin(np.arange(1600) / 10) * 0.3).astype("float32") if x is None else x
    buf = io.BytesIO()
    try:
        sf.write(buf, x, sr, format=fmt, subtype=subtype)
    except (RuntimeError, TypeError, ValueError) as e:  # (a libsndfile without that writer)
        pytest.skip(f"libsndfile cannot write {fmt} here: {e}")
    return buf.getvalue()


ID3 = b"ID3\x04\x00\x00\x00\x00\x00\x10" + b"\x00" * 16  # an empty ID3v2 tag, which libsndfile skips


@pytest.mark.parametrize("fmt,subtype", [("AIFF", "PCM_16"), ("AU", "PCM_16"), ("CAF", "PCM_16"), ("W64", "PCM_16"),
                                         ("RF64", "PCM_16"), ("NIST", "PCM_16"), ("IRCAM", "PCM_16"),
                                         ("VOC", "PCM_16"), ("SVX", "PCM_16"), ("PAF", "PCM_16")])
def test_audio_containers_beyond_wav_flac_ogg_mp3_are_refused_before_libsndfile(fmt, subtype, monkeypatch):
    """libsndfile parsed every container it knows from the request's bytes; only WAV, FLAC, OGG and MP3 reach it."""
    import soundfile as sf
    raw = _clip(fmt, subtype)
    monkeypatch.setattr(sf, "SoundFile", lambda *a, **k: pytest.fail("libsndfile opened the bytes"))
    with pytest.raises(ValueError, match=r"media 0: not readable audio \(WAV, FLAC, OGG or MP3\)$"):
        media._audio(raw, 0, 30.0)


@pytest.mark.parametrize("fmt", ["AIFF", "AU"])
def test_another_container_behind_an_id3_tag_is_refused_before_its_samples_are_read(fmt, frames_read):
    with pytest.raises(ValueError, match=f"media 0: {fmt} audio; send WAV, FLAC, OGG or MP3"):
        media._audio(ID3 + _clip(fmt, "PCM_16"), 0, 30.0)
    assert frames_read == []


@pytest.mark.parametrize("fmt,subtype,tag", [("WAV", "PCM_16", b""), ("WAV", "FLOAT", b""), ("WAVEX", "PCM_24", b""),
                                             ("FLAC", None, b""), ("FLAC", None, ID3), ("OGG", "VORBIS", b""),
                                             ("MP3", None, b""), ("MP3", None, ID3)])
def test_the_listed_audio_containers_are_read(fmt, subtype, tag):
    assert len(media._audio(tag + _clip(fmt, subtype), 0, 30.0)) > 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1e37])
def test_audio_with_nan_infinite_or_huge_samples_is_refused(bad):
    """One NaN sample spread through the resampling and into Gemma 4's audio features; a sine of amplitude 1e37
    overflows them."""
    np = pytest.importorskip("numpy")
    x = (np.sin(np.arange(4410) / 10) * 0.3).astype("float32")
    x[100] = bad
    with pytest.raises(ValueError, match="media 0: audio with NaN, infinite or larger than 2\\^32 samples"):
        media._audio(_clip("WAV", "FLOAT", x, 44100), 0, 30.0)


def test_float_audio_out_of_minus_one_to_one_is_still_read_as_before():
    """Integer PCM values written as floats (a usual mistake) are taken, unchanged."""
    np = pytest.importorskip("numpy")
    x = (np.sin(np.arange(1600) / 10) * 32767).astype("float32")
    assert np.array_equal(media._audio(_clip("WAV", "FLOAT", x), 0, 30.0), x)
