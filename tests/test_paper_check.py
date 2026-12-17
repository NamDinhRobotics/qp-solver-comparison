"""Synthetic documents for the offline row checker. No manuscript is required."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import paper_check as check


class PaperCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.pdf = self.folder / "private sample.pdf"
        self.pdf.touch()
        self.pages = ["Additional cover", "Supplement"]
        for number, (name, index, count, columns) in check.TABLES.items():
            tex = [r"\begin{tabular}{l}", r"Heading \\", r"\midrule"]
            body = [f"Table {number}: caption", "heading"]
            for i in range(1, count + 1):
                label = f"Row{number}.{i}"
                cells = [label, "$10^{-7}$"] + ["-3.20"] * (columns - 2)
                tex.append(" & ".join(cells) + r" \\")
                body.append(label + " 10−7\n" + "  ".join(cells[2:]))
            tex.extend([r"\bottomrule", r"\end{tabular}"])
            with (self.folder / f"tab_{name}.tex").open("a", encoding="utf-8") as f:
                f.write("\n".join(tex) + "\n")
            if index:
                self.pages[-1] += "\n" + "\n".join(body)
            else:
                self.pages.append("\n".join(body))
        self.text = "\f".join(self.pages)

    def run_check(self, text):
        result = subprocess.CompletedProcess([], 0, stdout=text.encode("utf-8"))
        with patch("paper_check.subprocess.run", return_value=result) as call:
            report = check.check_pdf(self.folder, self.pdf)
            self.assertEqual(call.call_args.args[0][:2], ["pdftotext", "-raw"])
            return report

    def test_without_manuscript_or_process(self):
        with patch("paper_check.subprocess.run") as mock:
            rows = check.extract_rows(self.folder)
            mock.assert_not_called()
        self.assertEqual(list(rows), list(range(3, 13)))
        self.assertEqual(sum(map(len, rows.values())), 82)
        self.assertNotEqual(rows[3], rows[4])

    def test_variable_front_matter_and_same_page_tables(self):
        result = self.run_check("First page\f" + self.text)
        self.assertEqual(result["matched_rows"], 82)
        self.assertEqual(result["expected_rows"], 82)
        self.assertEqual(result["tables"]["3"], {"page": 4, "matched_rows": 11})
        self.assertEqual(result["tables"]["4"]["page"], 4)
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("Row", json.dumps(result))

    def test_sign_precision_and_prefix_changes_fail(self):
        for old, new in [("10−7", "107"), ("10−7", "10+7"),
                         ("-3.20", "3.20"), ("-3.20", "-3.200"),
                         ("Row3.1", "Row3.11"), ("-3.20  -3.20", "-3.2  0-3.20")]:
            with self.subTest(change=new), self.assertRaisesRegex(ValueError, "Table 3, data row 1"):
                self.run_check(self.text.replace(old, new, 1))

    def test_wrong_order_or_row_migrated_to_next_table(self):
        table = self.pages[2].splitlines()
        first, second = table[2:4], table[4:6]
        reordered = table[:2] + second + first + table[6:]
        split = table.index("Table 4: caption")
        migrated = table[:split-2] + [table[split]] + table[split-2:split] + table[split+1:]
        for variant in [reordered, migrated]:
            with self.assertRaisesRegex(ValueError, "Table 3, data row"):
                self.run_check(self.text.replace(self.pages[2], "\n".join(variant)))

    def test_wrong_document_empty_scan_and_duplicate_captions(self):
        for text, message in [("Other content", "Missing Table 3"), ("\f\n", "No selectable"),
                              (self.text + "\fTable 3:", "multiple captions")]:
            with self.assertRaisesRegex(ValueError, message):
                self.run_check(text)

    def test_missing_file_or_tool(self):
        with self.assertRaisesRegex(ValueError, "PDF not found"):
            check.check_pdf(self.folder, self.folder / "missing.pdf")
        with patch("paper_check.subprocess.run", side_effect=FileNotFoundError()):
            with self.assertRaisesRegex(ValueError, "Install Poppler"):
                check.check_pdf(self.folder, self.pdf)

    def test_incomplete_fragments_fail_before_pdf_extraction(self):
        (self.folder / "tab_gpu.tex").write_text("", encoding="utf-8")
        with patch("paper_check.subprocess.run") as call:
            with self.assertRaisesRegex(ValueError, "tab_gpu.tex"):
                check.check_pdf(self.folder, self.pdf)
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
