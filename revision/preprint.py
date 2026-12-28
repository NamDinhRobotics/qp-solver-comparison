"""Check a local copy of arXiv:2510.21773v3 against the archive replay.

The optional original-PDF comparison uses the existing paper_check parser.
This command does not download, transmit or modify either PDF. Poppler's
pdftotext CLI must be on PATH. Only visible table rows are compared.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import paper_check as pc


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(tex, pdf):
    doc = pc._pdf_text(pdf)
    if 'arXiv:2510.21773v3' not in doc.split('\f', 1)[0]:
        raise ValueError('Please provide arXiv:2510.21773v3.')
    # Version 3 uses periods. A sentence beginning "Table 5." on p. 28
    # is a cross-reference, not a second table. Require caption openings.
    caption = re.compile(r'^Table (\d+)\. (?=Median solve|Solution quality|Speed at|Warm starting|'
                         r'OSQP|Native C\+\+|Per-call|ProxQP|What a GPU)', re.M)
    data = pc.extract_rows(tex)
    report = {}
    for page, text in enumerate(doc.split('\f'), 1):
        marks = list(caption.finditer(text))
        for i, m in enumerate(marks):
            number = int(m[1])
            if number not in data or number in report:
                raise ValueError('Unexpected or duplicate table')
            stop = marks[i+1].start() if i+1 < len(marks) else len(text)
            lines = text[m.end():stop].splitlines()
            segment = '\n'.join(pc._tokens(t) for t in lines if t.strip()
                                and not (number == 11 and t.strip().startswith('reference optimal value'))
                                and not (number == 12 and t.strip().startswith('batched ')))
            pos = 0
            for j, row in enumerate(data[number]):
                pattern = re.compile('^'+r'\s+'.join(re.escape(s) for s in row.split())+'$', re.M)
                found = pattern.match(segment, pos) if j else pattern.search(segment)
                if found is None:
                    raise ValueError(f'Table {number}, row {j+1}, page {page} did not match')
                pos = found.end()+1
            report[number] = dict(page=page, matched_rows=len(data[number]))
    if set(report) != set(pc.TABLES):
        raise ValueError('Missing table(s)')
    return dict(preprint='https://arxiv.org/abs/2510.21773v3',
                preprint_sha256=checksum(pdf),
                matched_rows=sum(len(a) for a in data.values()), tables=report,
                scope='Printed row labels, values and status symbols only. No textual similarity or unrounded data.',
                fragments={p.name:checksum(p) for p in sorted({Path(tex)/('tab_'+k[0]+'.tex')
                                                              for k in pc.TABLES.values()})})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables', type=Path, required=True)
    p.add_argument('--v3', type=Path, required=True)
    p.add_argument('--archive-pdf', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = compare(a.tables, a.v3)
    if a.archive_pdf:
        original = pc.check_pdf(a.tables, a.archive_pdf)
        result.update(archive=original, archive_pdf_sha256=checksum(a.archive_pdf))
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print('Matched', result['matched_rows'], 'rows in', len(result['tables']), 'tables')


if __name__ == '__main__':
    main()
