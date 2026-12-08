"""Regression tests for tasks and media defects."""
import io

import pytest

from basal import media, tasks


# ---------------------------------------------------------------- basal/tasks: prefix vs postfix currency leading signs

@pytest.mark.parametrize("state, s0, span, want_txt, lang, want_val", [
    ("Total: $-500", 9, "500", "-500", "en", -500),
    ("Total: €-100,50", 9, "100,50", "-100,50", "pl", -100.5),
    ("Total: $ - 500", 11, "500", "-500", "en", -500),
    ("Total: $- 500", 10, "500", "-500", "en", -500),
    ("£-50.25", 2, "50.25", "-50.25", "en", -50.25),
    ("(¥-1000)", 3, "1000", "-1000", "en", -1000),
])
def test_tasks_with_leading_sign_prefix_currency_negative(state, s0, span, want_txt, lang, want_val):
    assert state[s0:s0 + len(span)] == span
    got = tasks._with_leading_sign(state, s0, span)
    assert got == want_txt
    assert tasks.parse_number(got, lang=lang) == want_val


@pytest.mark.parametrize("text, lang, want", [
    ("$ - 500", "en", -500),
    ("$- 500", "en", -500),
    ("€ - 100,50", "pl", -100.5),
    ("Total: $-500", "en", -500),
    ("Total: €-100,50", "pl", -100.5),
    ("Total: $ - 500", "en", -500),
])
def test_tasks_parse_number_prefix_currency_negative(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


@pytest.mark.parametrize("state, span, want", [
    ("10$ - 20$", "20$", 20),
    ("10$ - 20$", "20", 20),
    ("10$ - 20$", "- 20$", 20),
    ("100€ - 50€", "50€", 50),
    ("100€ - 50€", "50", 50),
    ("100 € - 50 €", "50 €", 50),
    ("100€-50€", "50€", 50),
    ("100 - $50", "$50", 50),
    ("100 - $50", "50", 50),
    ("100 - $50", "- $50", 50),
])
def test_tasks_postfix_currency_ranges_stay_positive(state, span, want):
    s0 = state.rfind(span)
    assert s0 >= 0
    num_txt = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(num_txt, lang="en") == want


# ------------------------------------------------------------------ basal/media: wide float32/int32 TIFF before thumbnail

@pytest.mark.parametrize("val, split_col", [
    (3.4e38, 2048),
    (3.4028235e38, 2100),
])
def test_media_wide_float32_step_edge_does_not_overshoot_to_inf(val, split_col):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    arr = np.empty((4, 4200), dtype=np.float32)
    arr[:, :split_col] = -val
    arr[:, split_col:] = val
    buf = io.BytesIO()
    Image.fromarray(arr, mode="F").save(buf, "TIFF")

    out = media._image(buf.getvalue(), 0)
    assert out.size == (media.MAX_SIDE, 4)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((media.MAX_SIDE - 1, 0)) == (255, 255, 255)


def test_media_wide_float32_nan_and_inf_still_refused():
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    for bad in (np.nan, np.inf, -np.inf):
        arr = np.zeros((4, 4200), dtype=np.float32)
        arr[2, 100] = bad
        buf = io.BytesIO()
        Image.fromarray(arr, mode="F").save(buf, "TIFF")
        with pytest.raises(ValueError, match="NaN or infinite"):
            media._image(buf.getvalue(), 0)


def test_media_wide_int32_step_edge_decodes_cleanly():
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    arr = np.empty((4, 4200), dtype=np.int32)
    arr[:, :2048] = -2**31
    arr[:, 2048:] = 2**31 - 1
    buf = io.BytesIO()
    Image.fromarray(arr, mode="I").save(buf, "TIFF")

    out = media._image(buf.getvalue(), 0)
    assert out.size == (media.MAX_SIDE, 4)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((media.MAX_SIDE - 1, 0)) == (255, 255, 255)
