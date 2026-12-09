"""Regression tests for media defects."""
import io

import pytest

from basal import media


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
