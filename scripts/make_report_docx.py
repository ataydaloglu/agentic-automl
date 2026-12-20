"""Build report/report.docx from report/main.tex and report/refs.bib, so the LaTeX file stays the one source.

  python scripts/make_report_docx.py

Handles the LaTeX subset that main.tex uses: sections, itemize, tables (tabular with booktabs), figures,
lstlisting, \\textbf/\\emph/\\texttt/\\url, \\cite (numbered in order of first use, IEEE style), \\ref and simple
math. \\TODO{...} stays red. Layout: a plain report, Times New Roman 12 pt, numbered sections, captions below.
"""
import re
import unicodedata
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
RED = RGBColor(0xC0, 0x00, 0x00)
GREY = RGBColor(0x55, 0x55, 0x55)

MATH = [(r"\times", "×"), (r"\geq", "≥"), (r"\leq", "≤"), (r"\gamma", "γ"), (r"\in", "∈"), (r"\min", "min"),
        (r"\max", "max"), (r"\pm", "±"), (r"\,", " "), (r"\%", "%")]
SUPER = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SIMPLE = [("``", "“"), ("''", "”"), ("---", "—"), ("--", "–"), (r"\%", "%"), (r"\_", "_"), (r"\&", "&"),
          (r"\$", "$"), (r"\ ", " "), (r"\,", " "), ("~", " "), (r"\\", " "), (r"\i", "ı")]


# ---------------------------------------------------------------- parsing helpers
def group(s: str, i: int) -> tuple[str, int]:
    """s[i] == '{': return the content of the balanced group and the index after it."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 60])


def math_text(m: str) -> str:
    for a, b in MATH:
        m = m.replace(a, b)
    m = re.sub(r"\^\{([^}]*)\}", lambda x: x.group(1).translate(SUPER), m)
    m = re.sub(r"\^(\w)", lambda x: x.group(1).translate(SUPER), m)
    m = re.sub(r"_\{([^}]*)\}", lambda x: x.group(1).translate(SUB) if x.group(1).isdigit() else x.group(1), m)
    m = m.replace("\\", "").replace("{", "").replace("}", "")
    return m


def tt_plain(s: str) -> str:
    """Code text: only undo escapes, no dash or quote ligatures."""
    for a, b in ((r"\textbackslash", "\\"), (r"\{", "\x00"), (r"\}", "\x01"), (r"\_", "_"), (r"\%", "%"), (r"\&", "&"), (r"\$", "$"),
                 ("{", ""), ("}", ""), ("\x00", "{"), ("\x01", "}")):
        s = s.replace(a, b)
    return s


def plain(s: str) -> str:
    for a, b in SIMPLE:
        s = s.replace(a, b)
    return s


class Ctx:
    def __init__(self):
        self.labels: dict[str, str] = {}
        self.cites: list[str] = []


def runs(s: str, ctx: Ctx, fmt=frozenset()) -> list[tuple[str, frozenset]]:
    """Inline LaTeX -> [(text, {'b','i','tt','red'})]."""
    out, buf, i = [], "", 0

    def flush():
        nonlocal buf
        if buf:
            out.append((plain(buf), fmt))
            buf = ""

    while i < len(s):
        c = s[i]
        if c == "%" and (i == 0 or s[i - 1] != "\\"):  # comment to end of line
            j = s.find("\n", i)
            i = len(s) if j < 0 else j
            continue
        if c == "$":
            flush()
            j = s.index("$", i + 1)
            out.append((math_text(s[i + 1:j]), fmt | {"i"}))
            i = j + 1
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if m:
                name, k = m.group(1), i + m.end()
                if name in ("textbf", "emph", "texttt", "TODO", "url", "cite", "ref", "label", "textsc"):
                    flush()
                    arg, k2 = group(s, k)
                    if name == "textbf":
                        out += runs(arg, ctx, fmt | {"b"})
                    elif name == "emph":
                        out += runs(arg, ctx, fmt | {"i"})
                    elif name in ("texttt", "url"):
                        out.append((tt_plain(arg) if name == "texttt" else arg, fmt | {"tt"}))
                    elif name == "textsc":
                        out += runs(arg, ctx, fmt)
                    elif name == "TODO":
                        out += runs("[TODO: " + arg + "]", ctx, fmt | {"red", "b"})
                    elif name == "cite":
                        nums = []
                        for key in [x.strip() for x in arg.split(",")]:
                            if key not in ctx.cites:
                                ctx.cites.append(key)
                            nums.append(ctx.cites.index(key) + 1)
                        out.append(("[" + "], [".join(map(str, nums)) + "]", fmt))
                    elif name == "ref":
                        out.append((ctx.labels.get(arg, "??"), fmt))
                    i = k2
                    continue
                if name in ("centering", "footnotesize", "small", "noindent", "midrule", "toprule", "bottomrule"):
                    i = k
                    continue
                if name in ("ldots", "dots"):
                    buf += "…"
                    i = k
                    continue
            buf += s[i:i + 2] if i + 1 < len(s) and not s[i + 1].isalpha() else "\\"
            i += 2 if i + 1 < len(s) and not s[i + 1].isalpha() else 1
            continue
        if c in "{}":
            i += 1
            continue
        buf += c
        i += 1
    flush()
    # collapse whitespace across runs
    res = []
    for t, f in out:
        t = re.sub(r"\s+", " ", t)
        if not res:
            t = t.lstrip()
        if t:
            res.append((t, f))
    if res:
        res[-1] = (res[-1][0].rstrip(), res[-1][1])
    return res


def add_runs(par, items):
    for t, f in items:
        r = par.add_run(t)
        r.bold = "b" in f or None
        r.italic = "i" in f or None
        if "tt" in f:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        if "red" in f:
            r.font.color.rgb = RED


# ---------------------------------------------------------------- bibliography
def parse_bib(path: Path) -> dict[str, dict]:
    entries = {}
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r"@(\w+)\{([^,]+),", text):
        body, _ = group(text, m.end() - len(m.group(2)) - 2)
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{", body):
            val, _ = group(body, f.end() - 1)
            fields[f.group(1).lower()] = val
        fields["_type"] = m.group(1).lower()
        entries[m.group(2).strip()] = fields
    return entries


def bib_text(e: dict) -> str:
    def clean(s):
        marks = {"'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303"}
        s = re.sub(r"\\(['`\"^~])\{?(\w)\}?",
                   lambda m: unicodedata.normalize("NFC", m.group(2) + marks[m.group(1)]), s)
        return plain(s.replace("{", "").replace("}", ""))

    raw = e.get("author", "")
    if raw.startswith("{") and raw.endswith("}"):  # corporate author, e.g. {Qwen Team}
        return f'{clean(raw)}, “{clean(e.get("title", ""))},” {clean(e.get("journal", ""))}, {e.get("year", "")}.'
    names = [n.strip() for n in raw.split(" and ")]
    short = []
    for n in names:
        n = clean(n)
        if n == "others":
            short.append("et al.")
            continue
        parts = n.split()
        k = next((i for i, p in enumerate(parts[:-1]) if p[0].islower()), len(parts) - 1)  # "van der"
        short.append(" ".join([p[0] + "." for p in parts[:k]] + parts[k:]))
    if len(short) > 2 and short[-1] != "et al.":
        authors = ", ".join(short[:-1]) + ", and " + short[-1]
    elif len(short) == 2 and short[-1] != "et al.":
        authors = " and ".join(short)
    else:
        authors = " ".join(short).replace(" et al.", ", et al.")
    title = clean(e.get("title", ""))
    if e["_type"] == "inproceedings":
        s = f'{authors}, “{title},” in {clean(e.get("booktitle", ""))}'
        if "pages" in e:
            s += ", pp. " + plain(e["pages"])
    else:
        s = f'{authors}, “{title},” {clean(e.get("journal", ""))}'
        if "volume" in e:
            s += f', vol. {e["volume"]}'
        if "number" in e:
            s += f', no. {e["number"]}'
        if "pages" in e:
            s += ", pp. " + plain(e["pages"])
    return s + f', {e.get("year", "")}.'


# ---------------------------------------------------------------- document
def _tnr(style) -> None:
    """Times New Roman for every script; drop theme fonts, which would win over the name."""
    style.font.name = "Times New Roman"
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(a), None)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), "Times New Roman")


def setup(doc: Document) -> None:
    """Plain report look: one column, Times New Roman 12 pt, 1.15 line spacing, 2.5 cm margins."""
    st = doc.styles["Normal"]
    _tnr(st)
    st.font.size = Pt(12)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for name, size in (("Heading 1", 14), ("Heading 2", 12), ("List Bullet", 12)):
        h = doc.styles[name]
        _tnr(h)
        h.font.size = Pt(size)
        if name.startswith("Heading"):
            h.font.bold = True
            h.font.italic = False
            h.font.color.rgb = RGBColor(0, 0, 0)
            h.paragraph_format.space_before = Pt(18 if name == "Heading 1" else 12)
            h.paragraph_format.space_after = Pt(6)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.5)
        s.top_margin = s.bottom_margin = Cm(2.5)


def caption(doc, text_items, before=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    add_runs(p, text_items)
    for r in p.runs:
        r.font.size = Pt(11)
    return p


def table_rows(body: str) -> tuple[list[list[str]], set[int]]:
    """Rows of a tabular body; returns rows and indexes of rows followed by a rule (for header bold)."""
    rows, header_end = [], set()
    for chunk in re.split(r"\\\\", body):
        line = chunk.strip()
        if not line:
            continue
        if "\\midrule" in line:
            header_end.add(len(rows) - 1)
        line = re.sub(r"\\(toprule|midrule|bottomrule)", "", line).strip()
        if not line:
            continue
        rows.append([c.strip() for c in re.split(r"(?<!\\)&", line)])
    return rows, header_end


def add_table(doc, ctx, body):
    rows, header_end = table_rows(body)
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, r in enumerate(rows):
        cells = t.add_row().cells
        mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", r[0])
        if mc:
            merged = cells[0].merge(cells[ncol - 1])
            p = merged.paragraphs[0]
            add_runs(p, runs(mc.group(2), ctx))
            continue
        for ci, val in enumerate(r):
            p = cells[ci].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, runs(val, ctx, frozenset({"b"}) if ri in header_end else frozenset()))
            for run in p.runs:
                run.font.size = Pt(11)


def add_toc(doc) -> None:
    """A Word table-of-contents field (levels 1-2); Word fills it in (see export_pdf)."""
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(18)
    r = h.add_run("Contents")
    r.bold = True
    r.font.size = Pt(14)
    p = doc.add_paragraph()
    run = p.add_run()
    for kind, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None),
                       (None, None), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            run._r.append(el)
        elif text:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
            run._r.append(el)
        else:
            t = OxmlElement("w:t")
            t.text = "Right-click and choose Update Field to show the contents."
            run._r.append(t)
    doc.add_page_break()


def export_pdf(docx_path: Path) -> Path | None:
    """Fill in the contents table and save a PDF next to the .docx, through Word (Windows only)."""
    import subprocess
    pdf = docx_path.with_suffix(".pdf")
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx_path}'); "
          f"foreach ($t in $d.TablesOfContents) {{ $t.Update(); $g = $t.Range; $g.Font.Size = 10; "
          f"$g.ParagraphFormat.SpaceBefore = 0; $g.ParagraphFormat.SpaceAfter = 0; "
          f"$g.ParagraphFormat.LineSpacingRule = 0 }}; $d.Save(); "
          f"$d.SaveAs([ref]'{pdf}', [ref]17); $d.Close([ref]0); $w.Quit()")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if r.returncode != 0 or not pdf.exists():
        print("PDF export skipped (needs Microsoft Word):", r.stderr.strip()[-200:])
        return None
    return pdf


def first_pass_labels(body: str, ctx: Ctx) -> None:
    sec = sub = tab = fig = 0
    for m in re.finditer(r"\\(section|subsection)\*?\{|\\begin\{(table|figure)\*?\}|\\label\{([^}]*)\}", body):
        if m.group(1) == "section":
            sec, sub = sec + 1, 0
            last = str(sec)
        elif m.group(1) == "subsection":
            sub += 1
            last = f"{sec}.{sub}"
        elif m.group(2) == "table":
            tab += 1
            last = str(tab)
        elif m.group(2) == "figure":
            fig += 1
            last = str(fig)
        else:
            ctx.labels[m.group(3)] = last


def build() -> Path:
    tex = (REPORT / "main.tex").read_text(encoding="utf-8")
    bib = parse_bib(REPORT / "refs.bib")
    ctx = Ctx()
    pre, rest = tex.split(r"\begin{document}", 1)
    body = rest.split(r"\end{document}", 1)[0]
    first_pass_labels(body, ctx)

    doc = Document()
    setup(doc)

    title, _ = group(body, body.index(r"\title{") + len(r"\title"))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(re.sub(r"\s+", " ", plain(title.replace("\\\\", " "))))
    r.font.size = Pt(18)
    r.bold = True
    author, _ = group(body, body.index(r"\author{") + len(r"\author"))
    for part in re.findall(r"\\IEEEauthorblock[NA]\{", author):
        pass
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for name in ("N", "A"):
        k = author.find(r"\IEEEauthorblock" + name)
        if k >= 0:
            arg, _ = group(author, k + len(r"\IEEEauthorblock" + name))
            for i, line in enumerate(arg.split("\\\\")):  # \\ = line break
                if i:
                    p.add_run("\n")
                add_runs(p, runs(line.strip(), ctx))
            p.add_run("\n")

    main = body[body.index(r"\maketitle") + len(r"\maketitle"):]
    if main.lstrip().startswith(r"\tableofcontents"):
        main = main.split(r"\tableofcontents", 1)[1]
        add_toc(doc)
    sec = sub = tab = fig = 0
    pos = 0
    env_re = re.compile(r"\\begin\{(abstract|IEEEkeywords|itemize|table\*?|figure\*?|lstlisting)\}|"
                        r"\\(section|subsection)\*?\{|\\bibliography\{|\\bibliographystyle\{[^}]*\}")

    def paragraphs(text):
        for para in re.split(r"\n\s*\n", text):
            if re.sub(r"%.*", "", para).strip():
                it = runs(para, ctx)
                if it:
                    q = doc.add_paragraph()
                    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    add_runs(q, it)

    while True:
        m = env_re.search(main, pos)
        paragraphs(main[pos:m.start()] if m else main[pos:])
        if not m:
            break
        env, cmd = m.group(1), m.group(2)
        if cmd:
            heading, end = group(main, m.end() - 1)
            heading = re.sub(r"\\label\{[^}]*\}", "", heading)
            if cmd == "section" and m.group(0).endswith("*{"):  # unnumbered, e.g. the appendix
                doc.add_page_break()
                h = doc.add_heading(level=1)
                add_runs(h, runs(heading, ctx))
            elif cmd == "section":
                sec, sub = sec + 1, 0
                h = doc.add_heading(level=1)
                add_runs(h, [(f"{sec}. ", frozenset())] + runs(heading, ctx))
            else:
                sub += 1
                h = doc.add_heading(level=2)
                add_runs(h, [(f"{sec}.{sub} ", frozenset())] + runs(heading, ctx))
            lab = re.match(r"\s*\\label\{[^}]*\}", main[end:])
            pos = end + (lab.end() if lab else 0)
            continue
        if m.group(0).startswith(r"\bibliographystyle"):
            pos = m.end()
            continue
        if m.group(0).startswith(r"\bibliography"):
            _, end = group(main, m.end() - 1)
            h = doc.add_heading(level=1)
            add_runs(h, [("References", frozenset())])
            for n, key in enumerate(ctx.cites, 1):
                q = doc.add_paragraph()
                q.paragraph_format.left_indent = Cm(0.7)
                q.paragraph_format.first_line_indent = Cm(-0.7)
                rr = q.add_run(f"[{n}]  " + (bib_text(bib[key]) if key in bib else f"MISSING {key}"))
                rr.font.size = Pt(11)
            pos = end
            continue
        name = env.rstrip("*")
        end_tag = r"\end{" + env + "}"
        stop = main.index(end_tag, m.end())
        inner = main[m.end():stop]
        pos = stop + len(end_tag)
        if name == "abstract":
            h = doc.add_heading(level=1)
            add_runs(h, [("Abstract", frozenset())])
            q = doc.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(q, runs(inner, ctx))
        elif name == "IEEEkeywords":
            q = doc.add_paragraph()
            add_runs(q, [("Keywords: ", frozenset({"b"}))] + [(t, f | {"i"}) for t, f in runs(inner, ctx)])
        elif name == "itemize":
            for item in re.split(r"\\item\s*", inner)[1:]:
                q = doc.add_paragraph(style="List Bullet")
                q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(q, runs(item, ctx))
        elif name == "lstlisting":
            for line in inner.strip("\n").splitlines():
                q = doc.add_paragraph()
                q.paragraph_format.space_after = Pt(0)
                q.paragraph_format.left_indent = Cm(0.5)
                rr = q.add_run(line)
                rr.font.name = "Consolas"
                rr.font.size = Pt(9)
                rr.font.color.rgb = GREY
            doc.add_paragraph()
        elif name == "table":
            tab += 1
            cap, _ = group(inner, inner.index(r"\caption{") + len(r"\caption"))
            tb = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", inner, re.S)
            add_table(doc, ctx, tb.group(1))
            caption(doc, [(f"Table {tab}: ", frozenset({"b"}))] + runs(cap, ctx))
        elif name == "figure":
            fig += 1
            img = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", inner).group(2)
            q = doc.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.add_run().add_picture(str(REPORT / "figures" / img), width=Cm(16 if env.endswith("*") else 14))
            cap, _ = group(inner, inner.index(r"\caption{") + len(r"\caption"))
            caption(doc, [(f"Figure {fig}: ", frozenset({"b"}))] + runs(cap, ctx))
    out = REPORT / "report.docx"
    try:
        doc.save(out)
    except PermissionError:  # report.docx is open in Word: write next to it instead
        out = REPORT / "report_new.docx"
        doc.save(out)
        print("report.docx is open in Word, so the new version went to report_new.docx")
    return out


if __name__ == "__main__":
    out = build()
    print("wrote", out)
    pdf = export_pdf(out)
    if pdf:
        print("wrote", pdf)
