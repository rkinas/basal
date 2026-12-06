"""The READMEs that are a package's page (README.md: basal-engine's on PyPI; clients/python/README.md: basal-sdk's;
clients/typescript/README.md: basal-client's on npm) link the repository's files by their full GitHub URL: PyPI
resolves no relative link, so a link such as docs/API.md led to a pypi.org page that does not exist. Links within the
page (#models) stay as they are; every file linked on main exists in this tree."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["README.md", "clients/python/README.md", "clients/typescript/README.md"]
BLOB = "https://github.com/rkinas/basal/blob/main/"
LINK = re.compile(r"\]\(([^)\s]+)\)")


def targets(path):
    """The targets of the inline links and images of a Markdown file, outside its code blocks."""
    out, fence = [], False
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            out += LINK.findall(line)
    return out


@pytest.mark.parametrize("page", PAGES)
def test_a_package_page_links_files_by_their_full_url(page):
    found = targets(page)
    assert found, page
    assert [t for t in found if not re.match(r"(https?|mailto):|#", t)] == []
    missing = [t for t in found if t.startswith(BLOB) and not (ROOT / t[len(BLOB):].split("#")[0]).exists()]
    assert missing == []
