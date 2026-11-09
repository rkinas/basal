"""PDF files for the tests (pypdf writes them): pages of text in Helvetica, an outline, encryption, a page whose content
stream decompresses past pypdf's 75 MB limit, a font whose ToUnicode CMap maps a code to any UTF-16 value."""
import zlib


def make_pdf(path, pages, outline=(), user_password=None, owner_password=None, bomb_page=None, to_unicode=None):
    """pages: each a list of lines (an empty string between paragraphs; an empty list: a page without text); outline:
    (title, page index, parent title or None); bomb_page: that page's content is a Flate stream of 80 MB; to_unicode:
    {"41": "D800"}, the font's ToUnicode CMap (hex code -> hex UTF-16BE; other codes read as nothing)."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, StreamObject

    w = PdfWriter()
    font = w._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                           NameObject("/Subtype"): NameObject("/Type1"),
                                           NameObject("/BaseFont"): NameObject("/Helvetica")}))
    if to_unicode:
        cmap = DecodedStreamObject()
        chars = "\n".join(f"<{k}> <{v}>" for k, v in to_unicode.items())
        cmap.set_data(("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def\n"
                       "1 begincodespacerange <00> <FF> endcodespacerange\n"
                       f"{len(to_unicode)} beginbfchar\n{chars}\nendbfchar\n"
                       "endcmap CMapName currentdict /CMap defineresource pop end end").encode("ascii"))
        w.get_object(font)[NameObject("/ToUnicode")] = w._add_object(cmap)
    for i, lines in enumerate(pages):
        page = w.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        if i == bomb_page:
            s = StreamObject()
            s._data = zlib.compress(b" " * (80 * 2 ** 20), 9)
            s[NameObject("/Filter")] = NameObject("/FlateDecode")
        else:
            ops, y = [], 750
            for line in lines:
                if line:
                    text = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                    ops.append(f"BT /F1 11 Tf 50 {y} Td ({text}) Tj ET")
                y -= 28 if not line else 14
            s = DecodedStreamObject()
            s.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = w._add_object(s)
    items = {}
    for title, index, parent in outline:
        items[title] = w.add_outline_item(title, index, parent=items.get(parent))
    if user_password is not None or owner_password is not None:
        w.encrypt(user_password=user_password or "", owner_password=owner_password, algorithm="RC4-128")
    with open(path, "wb") as f:
        w.write(f)
    return path
