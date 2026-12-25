"""Text extraction for common office, web, and plain-text document formats."""
import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from docx import Document
from pypdf import PdfReader


class _HTMLText(HTMLParser):
    _blocks = {"address", "article", "br", "div", "h1", "h2", "h3", "li", "p", "section", "tr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip_depth = 0

    def handle_starttag(self, tag, _attrs):
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif not self._skip_depth and tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1
        elif not self._skip_depth and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)

    def text(self):
        return "\n".join(line.strip() for line in "".join(self.parts).splitlines() if line.strip())


class DocumentLoader:
    SUPPORTED_FORMATS = ("PDF", "DOCX", "PPTX", "XLSX", "TXT", "MD", "CSV", "HTML", "RTF", "JSON")

    @staticmethod
    def _record(text, file_path, page=None):
        text = (text or "").strip()
        return {"text": text, "source": Path(file_path).name, "page": page} if text else None

    @staticmethod
    def _read_text(file_path):
        data = Path(file_path).read_bytes()
        for encoding in ("utf-8-sig", "utf-16", "cp1252"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Text file encoding is not supported; save it as UTF-8 and try again.")

    def load_pdf(self, file_path):
        reader = PdfReader(file_path)
        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text(extraction_mode="layout")
            except (TypeError, NotImplementedError):
                text = page.extract_text()
            record = self._record(text, file_path, page_number)
            if record:
                documents.append(record)
        return documents

    def load_docx(self, file_path):
        doc = Document(file_path)
        parts = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        record = self._record("\n".join(parts), file_path)
        return [record] if record else []

    def load_pptx(self, file_path):
        from pptx import Presentation

        presentation = Presentation(file_path)
        documents = []
        for slide_number, slide in enumerate(presentation.slides, start=1):
            parts = []
            for shape in slide.shapes:
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        parts.append(" | ".join(cell.text.strip() for cell in row.cells))
                elif getattr(shape, "has_text_frame", False) and shape.text.strip():
                    parts.append(shape.text.strip())
            record = self._record("\n".join(parts), file_path, slide_number)
            if record:
                documents.append(record)
        return documents

    def load_xlsx(self, file_path):
        from openpyxl import load_workbook

        workbook = load_workbook(file_path, read_only=True, data_only=True)
        try:
            parts = []
            for sheet in workbook.worksheets:
                parts.append(f"Sheet: {sheet.title}")
                for row in sheet.iter_rows(values_only=True):
                    values = [str(value).strip() if value is not None else "" for value in row]
                    if any(values):
                        parts.append(" | ".join(values))
            record = self._record("\n".join(parts), file_path)
            return [record] if record else []
        finally:
            workbook.close()

    def load_csv(self, file_path):
        with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
            rows = [" | ".join(cell.strip() for cell in row) for row in csv.reader(file)]
        record = self._record("\n".join(rows), file_path)
        return [record] if record else []

    def load_html(self, file_path):
        parser = _HTMLText()
        parser.feed(self._read_text(file_path))
        record = self._record(parser.text(), file_path)
        return [record] if record else []

    def load_rtf(self, file_path):
        text = self._read_text(file_path)
        text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252"), text)
        text = re.sub(r"\\(?:par|line)\b ?", "\n", text, flags=re.IGNORECASE)
        text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
        text = re.sub(r"\\([^a-zA-Z])", r"\1", text)
        text = text.replace("{", "").replace("}", "")
        record = self._record(text, file_path)
        return [record] if record else []

    def load(self, file_path):
        extension = Path(file_path).suffix.lower()
        if extension == ".pdf":
            return self.load_pdf(file_path)
        if extension == ".docx":
            return self.load_docx(file_path)
        if extension == ".pptx":
            return self.load_pptx(file_path)
        if extension == ".xlsx":
            return self.load_xlsx(file_path)
        if extension == ".csv":
            return self.load_csv(file_path)
        if extension in {".html", ".htm"}:
            return self.load_html(file_path)
        if extension == ".rtf":
            return self.load_rtf(file_path)
        if extension in {".txt", ".md", ".json"}:
            record = self._record(self._read_text(file_path), file_path)
            return [record] if record else []
        raise ValueError(
            f"Unsupported file format: {extension or '(no extension)'}. "
            f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}."
        )
