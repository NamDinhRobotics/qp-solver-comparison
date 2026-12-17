"""Optional local comparison of the paper's displayed data rows with archived TeX.

Requires Poppler's pdftotext for the PDF step only. Compares printed values,
units, row labels and status symbols, not captions, headings or raw precision.
No PDF text, file name or author information is written to the report.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

# Fragment, tabular block (zero-based), data rows, columns.
TABLES = {
    3: ("timing", 0, 11, 7),
    4: ("timing", 1, 11, 6),
    5: ("accuracy", 0, 11, 10),
    6: ("matched", 0, 11, 9),
    7: ("wsctl", 0, 4, 8),
    8: ("osqpct", 0, 5, 11),
    9: ("native", 0, 6, 6),
    10: ("overhead", 0, 6, 4),
    11: ("proxqp", 0, 8, 5),
    12: ("gpu", 0, 9, 3),
}
_BODY = re.compile(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule\s*\\end\{tabular\}", re.S)
_CAPTION = re.compile(r"^[ \t]*Table\s+(\d+)\s*:", re.M)
_TEX = ((r"\texttt", ""), (r"\mathbf", ""), (r"\,", " "), (r"\times", "×"),
        (r"\to", "→"), (r"\xmark", "✗"), (r"\cmark", "✓"), (r"\%", "%"), ("--", "–"))


def _tokens(text):
    # Do not collapse column boundaries: "1 23" must not match "12 3".
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[A-Za-z]+|[^\s]", text.replace("−", "-")))


def _tex_row(line):
    for macro, glyph in _TEX:
        line = line.replace(macro, glyph)
    return _tokens(re.sub(r"[{}^$&]", " ", line))


def extract_rows(folder):
    """Return ordered normalized rows keyed by table number, for the original emitter."""
    rows = {}
    for table, (stem, index, count, columns) in TABLES.items():
        path = Path(folder) / f"tab_{stem}.tex"
        try:
            blocks = _BODY.findall(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read {path.name}") from exc
        if len(blocks) != (2 if stem == "timing" else 1):
            raise ValueError(f"Unexpected table structure in {path.name}")
        body = []
        for raw in blocks[index].splitlines():
            line = raw.strip()
            if not line or line == r"\midrule" or line.startswith((r"\multicolumn", r"\emph{batched")):
                continue
            if not line.endswith(r"\\") or line.count("&") != columns - 1:
                raise ValueError(f"Unexpected data format in Table {table}, row {len(body) + 1}")
            body.append(_tex_row(line[:-2]))
        if len(body) != count:
            raise ValueError(f"Table {table} has {len(body)} data rows, expected {count}")
        rows[table] = body
    return rows


def _pdf_text(pdf):
    path = Path(pdf).resolve()
    if not path.is_file():
        raise ValueError("Manuscript PDF not found")
    try:
        proc = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", str(path), "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        text = proc.stdout.decode("utf-8")
    except FileNotFoundError as exc:
        raise ValueError("Install Poppler (pdftotext) to compare a local PDF") from exc
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        raise ValueError("Cannot extract PDF text. Check that the PDF is readable and unlocked") from exc
    if not text.strip():
        raise ValueError("No selectable PDF text. Use the searchable manuscript, not a scan")
    return text


def _sections(text):
    """Locate numbered captions on each page. Never borrow rows from another table."""
    sections = {}
    for page, content in enumerate(text.split("\f"), start=1):
        captions = list(_CAPTION.finditer(content))
        for i, caption in enumerate(captions):
            number = int(caption.group(1))
            if number not in TABLES:
                continue
            if number in sections:
                raise ValueError(f"Ambiguous PDF: multiple captions for Table {number}")
            end = captions[i+1].start() if i+1 < len(captions) else len(content)
            lines = content[caption.end():end].splitlines()
            # Two internal headers occur between groups of data rows.
            lines = [line for line in lines if line.strip()
                     and not (number == 11 and line.strip().startswith("reference optimal value"))
                     and not (number == 12 and line.strip().startswith("batched "))]
            sections[number] = page, "\n".join(_tokens(line) for line in lines)
    return sections


def check_pdf(folder, pdf):
    """Compare all 82 body rows. Return counts and one-based PDF pages or raise ValueError."""
    rows = extract_rows(folder)
    sections = _sections(_pdf_text(pdf))
    tables = {}
    for number, expected in rows.items():
        if number not in sections:
            raise ValueError(f"Missing Table {number} in PDF text. Check the manuscript version and text layer")
        page, section = sections[number]
        cursor = 0
        for i, row in enumerate(expected, start=1):
            # A displayed row may span multiple lines but must start and end
            # on line boundaries. Enforce adjacency after the first data row.
            pattern = re.compile("^" + r"\s+".join(map(re.escape, row.split())) + "$", re.M)
            match = pattern.search(section) if i == 1 else pattern.match(section, cursor)
            if match is None:
                raise ValueError(f"PDF mismatch at Table {number}, data row {i}, PDF page {page}")
            cursor = match.end() + 1
        tables[str(number)] = {"page": page, "matched_rows": len(expected)}
    return {"expected_rows": sum(v[2] for v in TABLES.values()),
            "matched_rows": sum(v["matched_rows"] for v in tables.values()), "tables": tables}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory of nine regenerated TeX fragments")
    parser.add_argument("pdf", type=Path, help="Local searchable manuscript PDF")
    args = parser.parse_args()
    try:
        print(json.dumps(check_pdf(args.folder, args.pdf), indent=2))
    except ValueError as error:
        parser.error(str(error))
