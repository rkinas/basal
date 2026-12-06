"""Acceptance tests, written from the review's description alone, for media decoding (16-bit and float images, audio
containers outside the documented four, non-finite audio samples), basal-attach --force with a stale chat template,
a placeholder left in docs/FINETUNE.md, and basal-bench's handling of a mistyped mode and of --out."""
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import pytest

from basal import media
from basal.server import http_status
from tests.test_server import FakeServer

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

ROOT = Path(__file__).resolve().parents[2]


def b64(raw):
    return base64.b64encode(raw).decode()


def image_bytes(im, fmt):
    buf = io.BytesIO()
    im.save(buf, fmt)
    return buf.getvalue()


def gradient16():
    """A 16-bit grayscale left-to-right gradient over the full 0..65535 range: mean 127.5 once scaled to 8 bits."""
    row = np.linspace(0, 65535, 512).round().astype(np.uint16)
    im = Image.fromarray(np.tile(row, (64, 1)))
    assert im.mode.startswith("I;16") or im.mode == "I"
    return im


def gray_stats(im):
    a = np.asarray(im.convert("L"), dtype=np.float64)
    return a.mean(), float((a >= 254).mean()), float((a <= 1).mean())


class MediaServer(FakeServer):
    """Server.decide with a stub media backend that records the images and audio the engine would get."""
    def __init__(self):
        super().__init__([0.8, 0.2])
        self.fmt, self.max_options, self.orders = 2, 255, 1
        self.images, self.audio = [], []
        srv = self

        class B:
            policies, media_kinds, max_audio_s = {}, ("image", "audio"), 30.0

            def run_media(self, msgs, ids, images, audio, soft, *_, **__):
                srv.images.extend(images)
                srv.audio.extend(audio)
                return [(list(srv.pos_probs), 300, 280) for _ in msgs]
        self.backend = B()

    def code_ids(self, prompt, k):
        return list(range(k))


def media_body(item):
    return {"state": "", "lang": "en", "media": [item],
            "questions": {"q": {"type": "noul", "instructions": "Is there a receipt in the picture?"}}}


# --- H5: 16-bit grayscale and float images ------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_mk_h5__16bit_grayscale_gradient_keeps_its_brightness(fmt):
    """The reviewer's case: a 16-bit gradient came out with mean 254 (expected 127.5), 99.6% of pixels saturated."""
    raw = image_bytes(gradient16(), fmt)
    (im,), _, _ = media.decode([{"type": "image", "data": b64(raw)}], ("image",))
    mean, white, _ = gray_stats(im)
    assert abs(mean - 127.5) < 4, f"{fmt} 16-bit gradient decoded with mean {mean:.1f}, expected about 127.5"
    assert white < 0.05, f"{white:.1%} of the pixels are saturated white"


def test_mk_h5__float_tiff_in_0_to_1_is_not_a_black_frame():
    """A float TIFF normalised to 0..1: decoded to its range, or refused with ValueError (HTTP 422); never black."""
    row = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    im = Image.fromarray(np.tile(row, (64, 1)))
    assert im.mode == "F"
    raw = image_bytes(im, "TIFF")
    try:
        (out,), _, _ = media.decode([{"type": "image", "data": b64(raw)}], ("image",))
    except ValueError:
        return  # refused: an invalid request, HTTP 422
    mean, _, black = gray_stats(out)
    assert abs(mean - 127.5) < 8, f"float TIFF 0..1 decoded with mean {mean:.1f} (black is 0), expected about 127.5"
    assert black < 0.05, f"{black:.1%} of the pixels are black"


def test_mk_h5__16bit_png_reaches_the_engine_as_the_gradient_not_a_white_frame():
    """Through Server.decide (the request path of basal-serve --media on): the image the engine gets."""
    srv = MediaServer()
    raw = image_bytes(gradient16(), "PNG")
    asyncio.run(srv._run(media_body({"type": "image", "data": b64(raw)})))
    (im,) = srv.images
    mean, white, _ = gray_stats(im)
    assert abs(mean - 127.5) < 4 and white < 0.05, f"engine got mean {mean:.1f}, {white:.1%} saturated"


# --- M25 / M26: audio containers and non-finite samples -----------------------------------------------------------


def audio_bytes(fmt, subtype=None, x=None, sr=16000):
    sf = pytest.importorskip("soundfile")
    if x is None:
        t = np.arange(sr // 2) / sr
        x = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt, subtype=subtype)
    return buf.getvalue()


DOCUMENTED = [("WAV", "PCM_16"), ("FLAC", "PCM_16"), ("OGG", "VORBIS"), ("MP3", "MPEG_LAYER_III")]


@pytest.mark.parametrize("fmt", ["AIFF", "AU", "CAF", "W64"])
def test_mk_m25__audio_outside_wav_flac_ogg_mp3_is_refused(fmt):
    """Audio accepts only the four documented containers (WAV, FLAC, OGG, MP3): another libsndfile container is
    refused with ValueError (HTTP 422) before its parser reads samples. The documented four still decode."""
    pytest.importorskip("scipy.signal")
    sf = pytest.importorskip("soundfile")
    if fmt not in sf.available_formats():
        pytest.skip(f"libsndfile here cannot write {fmt}")
    for ok, subtype in DOCUMENTED:
        if ok in sf.available_formats():
            _, (x,), _ = media.decode([{"type": "audio", "data": b64(audio_bytes(ok, subtype))}], ("audio",), 30.0)
            assert x.ndim == 1 and len(x) > 0, ok
    raw = audio_bytes(fmt, "PCM_16")
    with pytest.raises(ValueError):
        media.decode([{"type": "audio", "data": b64(raw)}], ("audio",), 30.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("sr", [16000, 44100])
def test_mk_m26__non_finite_audio_samples_are_refused(bad, sr):
    """One NaN (or inf) sample in a float WAV: refused with ValueError (HTTP 422), not passed on (after resampling one
    NaN spread to 22 samples)."""
    pytest.importorskip("scipy.signal")
    t = np.arange(sr // 2) / sr
    x = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[len(x) // 3] = bad
    raw = audio_bytes("WAV", "FLOAT", x, sr)
    try:
        _, (out,), _ = media.decode([{"type": "audio", "data": b64(raw)}], ("audio",), 30.0)
    except ValueError:
        return
    n = int((~np.isfinite(out)).sum())
    raise AssertionError(f"audio with a {bad} sample at {sr} Hz decoded, {n} non-finite samples passed on")


def test_mk_m26__nan_audio_through_decide_is_a_422_and_never_reaches_the_engine():
    pytest.importorskip("scipy.signal")
    x = np.zeros(8000, dtype=np.float32)
    x[100] = float("nan")
    srv = MediaServer()
    try:
        asyncio.run(srv._run(media_body({"type": "audio", "data": b64(audio_bytes("WAV", "FLOAT", x))})))
    except Exception as e:  # noqa: BLE001 - its HTTP status is what is checked
        assert http_status(e) == 422, f"{type(e).__name__}: {e}"
        assert srv.audio == []
        return
    bad = [int((~np.isfinite(a)).sum()) for a in srv.audio]
    raise AssertionError(f"a NaN clip was answered; the engine got {bad} non-finite samples")


# --- M24: basal-attach --force and a stale chat_template.jinja ----------------------------------------------------


BASE_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")
CUSTOM_TEMPLATE = ("{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
                   "{% if add_generation_prompt %}[assistant] {% endif %}")


def base_with_template_in_tokenizer_config(path):
    """A base model directory whose tokenizer keeps its chat template in tokenizer_config.json (no
    chat_template.jinja), as many Hub models do."""
    from tests.test_attach import tokenizer
    path.mkdir()
    tokenizer(template=BASE_TEMPLATE).save_pretrained(path)
    cfg_file = path / "tokenizer_config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg["chat_template"] = BASE_TEMPLATE
    cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
    (path / "chat_template.jinja").unlink(missing_ok=True)
    (path / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    from transformers import AutoTokenizer
    assert AutoTokenizer.from_pretrained(path).chat_template == BASE_TEMPLATE
    return path


def test_mk_m24__attach_force_does_not_keep_an_earlier_runs_chat_template(tmp_path):
    """basal-attach BASE --out OUT --chat-template FILE, then basal-attach BASE --out OUT --force: the second run
    serves the base's own template (the earlier run's chat_template.jinja is not kept) and records "the base's" only
    when that is what the tokenizer serves."""
    from transformers import AutoTokenizer

    from basal.attach import main
    base = base_with_template_in_tokenizer_config(tmp_path / "base")
    custom = tmp_path / "custom.jinja"
    custom.write_text(CUSTOM_TEMPLATE, encoding="utf-8")
    out = tmp_path / "out"
    main([str(base), "--out", str(out), "--chat-template", str(custom)])
    assert AutoTokenizer.from_pretrained(out).chat_template == CUSTOM_TEMPLATE
    main([str(base), "--out", str(out), "--force"])
    served = AutoTokenizer.from_pretrained(out).chat_template
    recorded = json.loads((out / "basal.json").read_text(encoding="utf-8"))["attached"]["chat_template"]
    assert not (recorded == "the base's" and served != BASE_TEMPLATE), \
        "basal.json records the base's chat template, but the tokenizer serves the earlier run's chat_template.jinja"
    assert served == BASE_TEMPLATE, "the earlier run's chat_template.jinja is still served after --force"
    assert recorded == "the base's"


# --- M34: docs/FINETUNE.md placeholder ----------------------------------------------------------------------------


def test_mk_m34__finetune_doc_has_no_results_placeholder():
    text = (ROOT / "docs" / "FINETUNE.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    bare = [i + 1 for i, line in enumerate(lines) if line.strip() in ("RESULTS", "[[RESULTS]]", "TODO", "TBD")]
    assert not bare, f"docs/FINETUNE.md: a bare placeholder on line(s) {bare}"
    for i, line in enumerate(lines):  # "The toy file ... gave, on ...:" must be followed by the numbers
        if "gave" in line and line.rstrip().endswith(":"):
            nxt = next((x for x in lines[i + 1:] if x.strip()), "")
            assert nxt.lstrip().startswith(("|", "```", "-", "*")) or any(c.isdigit() for c in nxt), \
                f"docs/FINETUNE.md:{i + 1}: {line.strip()!r} is followed by {nxt.strip()!r}, not results"


# --- M35: basal-bench, a mistyped mode and --out ------------------------------------------------------------------


class FakeEngine:
    tok = None

    def run(self, prompts, ids):
        return [[0.7, 0.3] for _ in prompts]

    def run_shared(self, items):
        return [[[0.7, 0.3], [0.4, 0.6]] for _ in items]


@pytest.fixture
def bench_env(tmp_path, monkeypatch):
    from basal import bench as bench_module
    monkeypatch.setattr(bench_module, "model_format", lambda md: 1)
    monkeypatch.setattr(bench_module, "device_name", lambda be=None: "cpu")
    monkeypatch.setattr(bench_module, "groups_for", lambda tok, qs, fmt=1: [
        (q, [[0, 1], [1, 0]], ["p0", "p1"], [[1, 2], [1, 2]]) for q in qs])
    f = tmp_path / "q.jsonl"
    f.write_text("".join(json.dumps({"state": f"s{i}", "question": "?", "options": ["a", "b"], "gold": i % 2}) + "\n"
                         for i in range(8)), encoding="utf-8")
    return bench_module, str(f)


def test_mk_m35__mistyped_mode_is_refused_before_the_model_is_resolved(bench_env, monkeypatch, capsys):
    bench_module, questions = bench_env
    touched = []

    def no_resolve(*a, **k):
        touched.append("resolve")
        raise AssertionError("the model was resolved (downloaded) before the modes were checked")

    def no_build(*a, **k):
        touched.append("build")
        raise AssertionError("an engine was built before the modes were checked")
    monkeypatch.setattr(bench_module, "resolve", no_resolve)
    monkeypatch.setattr(bench_module, "build", no_build)
    monkeypatch.setattr(sys, "argv", ["basal-bench", "--model", "some/model", "--modes", "eager", "fsat",
                                      "--questions", questions])
    with pytest.raises(SystemExit) as e:
        bench_module.main()
    assert touched == []
    said = f"{e.value.code if isinstance(e.value.code, str) else ''}\n{capsys.readouterr().err}"
    assert "fsat" in said, f"the refusal does not name the mistyped mode: {said!r}"


def test_mk_m35__out_keeps_the_rows_of_modes_that_ran_before_a_later_failure(bench_env, tmp_path, monkeypatch):
    bench_module, questions = bench_env
    monkeypatch.setattr(bench_module, "resolve", lambda *a, **k: tmp_path)

    def build(mode, *a, **k):
        if mode == "eager":
            return FakeEngine()
        raise RuntimeError(f"mode {mode}: the engine failed to load")
    monkeypatch.setattr(bench_module, "build", build)
    out = tmp_path / "rows.json"
    monkeypatch.setattr(sys, "argv", ["basal-bench", "--model", "some/model", "--modes", "eager", "fast",
                                      "--questions", questions, "--lat-n", "2", "--out", str(out)])
    try:
        bench_module.main()
    except (RuntimeError, SystemExit):
        pass
    assert out.exists(), "--out was not written: the eager row was lost when the next mode failed"
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["mode"] for r in rows if isinstance(r, dict)][:1] == ["eager"]
