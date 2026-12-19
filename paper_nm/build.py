"""Build the Nature Methods manuscript: number citations by first appearance (main text, then
Methods), insert Table 1, count words, and render .md -> .docx with figures appended.

python paper_nm/build.py   ->  paper_nm/out/Lin_NatureMethods_Manuscript.docx (+ .md, word_counts.json)
Needs pandoc >= 3 and python-docx.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from references import REFS  # noqa: E402

G = HERE.parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
src = (HERE / "manuscript_nm.md").read_text(encoding="utf-8")

# ---------------- numbering
order = []
for m in re.finditer(r"\{\{([^}]+)\}\}", src):
    for k in [x.strip().removeprefix("ref:") for x in m.group(1).split(",")]:
        if k not in REFS:
            raise SystemExit(f"unknown reference key {k}")
        if k not in order:
            order.append(k)
num = {k: i + 1 for i, k in enumerate(order)}
main_part = src.split("<!--/MAIN-->")[0]
n_main = len({k.strip().removeprefix("ref:") for m in re.finditer(r"\{\{([^}]+)\}\}", main_part) for k in m.group(1).split(",")})


def compress(ns):
    ns = sorted(set(ns))
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(f"{ns[i]}–{ns[j]}" if j - i >= 2 else ",".join(str(x) for x in ns[i:j + 1]))
        i = j + 1
    return ",".join(out)


text = re.sub(r"\{\{ref:([^}]+)\}\}", lambda m: str(num[m.group(1).strip()]), src)
text = re.sub(r"\s*\{\{([^}]+)\}\}", lambda m: "^" + compress([num[k.strip()] for k in m.group(1).split(",")]) + "^", text)
reflist = "\n".join(f"{num[k]}. {REFS[k]}" for k in order)
unused = [k for k in REFS if k not in num]
text = text.replace("<!--REFS-->", reflist)

# ---------------- Table 1
T = """| Locked prediction | Criterion | Seremban | Bentong | Penang | Tangkak | Labis |
|:------------------------------|:---------|:----------|:----------|:---------|:---------|:---------|
| **Durian farms** (5 new farms, each scored only after its lock) | | | | | | |
| P1 YOLO11n below the midpoint of its held-out-farm and random-split figures | < 0.3255 | 0.298 held | 0.130 held | 0.154 held | 0.132 held | 0.147 held |
| P2 YOLO11n within the range of the eight held-out farms (six-detector means) | 0.094–0.356 | 0.298 held | 0.130 held | 0.154 held | 0.132 held | 0.147 held |
| P3 Spread of the five detectors' means | ≤ 0.05 | 0.041 held | 0.052 **not held** | 0.067 **not held** | 0.028 held | 0.056 **not held** |
| P4 A psyllid class among YOLO11n's two lowest | — | held | held | held | held | held |
| **Preregistered replication** | | **CCT-20** | **RDD2022** | | | |
| E1 Random split above the LOSO mean for every detector | 3 of 3 | 3 of 3, supported | 3 of 3, supported | | | |
| E2 Site share ≥ 0.50 and above the detector share | ≥ 0.50 | 0.73 vs 0.16, supported | 0.97 vs 0.004, supported | | | |
| E3 New locations inside the LOSO range (YOLO11n) | binomial P ≥ 0.05 | 8 of 10, P = 0.57, consistent | n/a | | | |
| E4 New locations below the random split (YOLO11n) | sign test P < 0.05 | 8 of 10, P = 0.055, **not supported** | n/a | | | |
"""
text = text.replace("<!--TABLE1-->", T)


# ---------------- word counts
def words(s):
    s = re.sub(r"<!--.*?-->", "", s)
    s = re.sub(r"\^[^^]*\^", "", s)
    s = re.sub(r"^#+ .*$", "", s, flags=re.M)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-–.]*", s))


def between(s, a, b):
    return s.split(a)[1].split(b)[0]


wc = {"abstract": words(between(text, "<!--ABSTRACT-->", "<!--/ABSTRACT-->")),
      "main_text": words(between(text, "<!--MAIN-->", "<!--/MAIN-->")),
      "methods": words(between(text, "<!--METHODS-->", "<!--/METHODS-->")),
      "references_total": len(order), "references_main_text": n_main, "unused_reference_keys": unused,
      "display_items": 6}
legends = between(text, "# Figure legends", "# Tables")
wc["legend_words"] = {f"Fig{i}": words(p) for i, p in enumerate(re.split(r"\n\s*\n", legends.strip()), start=1)}
json.dump(wc, open(OUT / "word_counts.json", "w"), indent=1)
print(json.dumps(wc, indent=1))

# ---------------- figures appended for review
PB = '\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'
figs = PB.join(f"![Fig. {i}](../../figures_nm/Fig{i}.png){{width=6.5in}}" for i in range(1, 6))
text = text.replace("# Figure legends", PB + "# Figure legends").replace("# Tables", PB + "# Tables")
text = text + PB + "# Figures\n\n" + figs + "\n"
md = OUT / "Lin_NatureMethods_Manuscript.md"
md.write_text(text, encoding="utf-8")

# ---------------- docx
ref = HERE / "reference.docx"
cmd = ["pandoc", str(md), "-o", str(OUT / "Lin_NatureMethods_Manuscript.docx"), "--resource-path", str(OUT),
       "-f", "markdown+superscript+subscript+pipe_tables-auto_identifiers"]
if ref.exists():
    cmd += ["--reference-doc", str(ref)]
subprocess.run(cmd, check=True, cwd=OUT)
print("written", OUT / "Lin_NatureMethods_Manuscript.docx")

# ---------------- post-process: compact Table 1, single-spaced cells, fixed column widths
from docx import Document  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402

docx_path = OUT / "Lin_NatureMethods_Manuscript.docx"
d = Document(str(docx_path))
widths = [Cm(4.6), Cm(2.0)] + [Cm(1.9)] * 5
for t in d.tables:
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            if i < len(widths):
                cell.width = widths[i]
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(8.5)
d.save(str(docx_path))
print("table post-processed")
