"""scripts/check_release_text.py, the release workflow's check (on the tag) that the release's public text is final, on
trees written here: a released tree passes; a [[DAY]] left in README.md, WHATS_NEW's top section or the release notes,
a RELEASE_DATE that is not WHATS_NEW's date, release notes with another date and a top section of another version are
each named. On this tree its readers find what they read (the date itself is filled in on the release day)."""
import re

import pytest

from basal import __version__
from scripts import check_release_text as crt

WHATS_NEW = """# What is new in basal 3.0.5

Released 7 December 2026. Serving for the looped models.

- **A change**: what it does.

# What is new in basal 3.0.3

Released 2 December 2026. The first 3.x release; [[3, 0]] in an old section is no placeholder.
"""


def write_tree(root, readme="3.0.5 on 7 December 2026.\n", whats_new=WHATS_NEW,
               notes="# basal 3.0.5 release notes\n\nReleased 7 December 2026. Fixes.\n", date="2026-12-07",
               version="3.0.5"):
    (root / "basal").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "basal" / "__init__.py").write_text(f'"""basal."""\n__version__ = "{version}"\n', encoding="utf-8")
    (root / "basal" / "server.py").write_text(
        f'import os\nRELEASE_DATE = "{date}"  # the engine\'s release date (GET /v1/models)\n', encoding="utf-8")
    (root / "README.md").write_text(readme, encoding="utf-8")
    (root / "docs" / "WHATS_NEW.md").write_text(whats_new, encoding="utf-8")
    if notes is not None:
        (root / "docs" / "RELEASE_NOTES_3_0_5.md").write_text(notes, encoding="utf-8")
    return root


def test_a_released_tree_passes(tmp_path, capsys):
    root = write_tree(tmp_path)
    assert crt.problems(root) == []
    assert crt.main([str(root)]) == 0 and capsys.readouterr().out == "release text: ok\n"
    assert crt.problems(write_tree(tmp_path / "no_notes", notes=None)) == []  # (a release without release notes)


@pytest.mark.parametrize("where", ["README.md", "docs/WHATS_NEW.md", "docs/RELEASE_NOTES_3_0_5.md"])
def test_a_day_left_to_fill_in_is_named(tmp_path, capsys, where):
    root = write_tree(tmp_path)
    path = root / where
    path.write_text(path.read_text(encoding="utf-8").replace("7 December", "[[DAY]] December", 1), encoding="utf-8")
    line = 1 if where == "README.md" else 3
    found = crt.problems(root)
    assert any(p.startswith(f"{where}") and f", line {line}: " in p and "[[DAY]] December 2026." in p
               for p in found), found
    assert crt.main([str(root)]) == 1 and "[[DAY]]" in capsys.readouterr().out


def test_release_date_must_be_whats_new_s_date(tmp_path):
    assert crt.problems(write_tree(tmp_path / "a", date="2026-12-03")) == [
        "basal/server.py: RELEASE_DATE is 2026-12-03, docs/WHATS_NEW.md says 2026-12-07"]
    assert crt.problems(write_tree(tmp_path / "b", date="")) == [
        "basal/server.py: RELEASE_DATE is , docs/WHATS_NEW.md says 2026-12-07"]


def test_release_notes_with_another_date_are_named(tmp_path):
    root = write_tree(tmp_path, notes="# basal 3.0.5 release notes\n\nReleased 8 December 2026.\n")
    assert crt.problems(root) == ["docs/RELEASE_NOTES_3_0_5.md: released 2026-12-08, docs/WHATS_NEW.md says 2026-12-07"]


def test_whats_new_without_a_date_or_of_another_version(tmp_path):
    undated = WHATS_NEW.replace("Released 7 December 2026.", "Released in December.")
    assert crt.problems(write_tree(tmp_path / "a", whats_new=undated)) == [
        'docs/WHATS_NEW.md: the top section has no "Released <day> <month> <year>"']
    found = crt.problems(write_tree(tmp_path / "b", version="3.0.6"))
    assert found == ["docs/WHATS_NEW.md: the top section is for 3.0.5, basal/__init__.py has 3.0.6"]
    nonday = WHATS_NEW.replace("7 December", "31 November")
    assert crt.problems(write_tree(tmp_path / "c", whats_new=nonday, notes=None)) == [
        "basal/server.py: RELEASE_DATE is 2026-12-07, docs/WHATS_NEW.md says 31 November 2026 (no such day)"]


def test_this_tree_s_files_are_read():
    """The readers match this tree's files as they are written, so the check on the tag tests their content."""
    assert crt.version() == __version__
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", crt.release_date())
    assert crt.top_section().startswith(f"# What is new in basal {__version__}\n")
    assert crt.top_section().count("\n# ") == 0
