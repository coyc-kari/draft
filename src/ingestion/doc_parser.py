import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.ingestion.metadata_extractor import MetadataExtractor

logger = logging.getLogger(__name__)


@dataclass
class ParsedDocument:
    source_path: str
    text: str
    metadata: dict


class DocParser:
    """
    Parses local PDF/DOCX/TXT/MD files.
    Docling integration is attempted when available. If docling is not installed,
    the parser falls back to lightweight readers where possible.
    """

    def __init__(self, metadata_extractor: Optional[MetadataExtractor] = None):
        self.metadata_extractor = metadata_extractor or MetadataExtractor()

    def parse(self, file_path: str | Path) -> Optional[ParsedDocument]:
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            logger.error("Document not found: %s", path)
            return None

        ext = path.suffix.lower()
        try:
            if ext in (".txt", ".md"):
                text = path.read_text(encoding="utf-8", errors="ignore")
            elif ext in (".pdf", ".docx"):
                text = self._parse_with_docling(path)
            else:
                logger.warning("Unsupported document type: %s", path)
                return None
        except Exception as exc:
            logger.error("Failed to parse document %s: %s", path, exc)
            return None

        text = self._normalize(text)
        if not text:
            logger.warning("Empty text extracted from %s", path)
            return None

        metadata = self.metadata_extractor.extract_for_file(
            file_path=path,
            text=text,
            title=path.stem,
            mime_type=self._guess_mime(path),
        )
        return ParsedDocument(source_path=str(path), text=text, metadata=metadata)

    def parse_many(self, paths: list[str | Path]) -> list[ParsedDocument]:
        result: list[ParsedDocument] = []
        for path in paths:
            parsed = self.parse(path)
            if parsed:
                result.append(parsed)
        return result

    def parse_dir(self, directory: str | Path, recursive: bool = True) -> list[ParsedDocument]:
        root = Path(directory)
        if not root.exists():
            logger.warning("Directory does not exist: %s", root)
            return []

        patterns = ("*.pdf", "*.docx", "*.txt", "*.md")
        files: list[Path] = []
        for pattern in patterns:
            if recursive:
                files.extend(root.rglob(pattern))
            else:
                files.extend(root.glob(pattern))
        files.sort()
        return self.parse_many(files)

    def export_json(self, docs: list[ParsedDocument], output_path: str | Path) -> None:
        payload = [
            {
                "source_path": doc.source_path,
                "text": doc.text,
                "metadata": doc.metadata,
            }
            for doc in docs
        ]
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _parse_with_docling(self, path: Path) -> str:
        try:
            from docling.document_converter import DocumentConverter
        except Exception as exc:
            raise RuntimeError(
                "Docling is not installed. Add docling to requirements to parse PDF/DOCX."
            ) from exc

        converter = DocumentConverter()
        result = converter.convert(str(path))

        # docling result API may vary by version.
        if hasattr(result, "document") and hasattr(result.document, "export_to_markdown"):
            return result.document.export_to_markdown()
        if hasattr(result, "document") and hasattr(result.document, "text"):
            return result.document.text or ""
        if hasattr(result, "text"):
            return result.text or ""
        raise RuntimeError(f"Unsupported Docling result type for file: {path}")

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
        return text.strip()

    @staticmethod
    def _guess_mime(path: Path) -> str:
        ext = path.suffix.lower()
        if ext == ".pdf":
            return "application/pdf"
        if ext == ".docx":
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if ext == ".txt":
            return "text/plain"
        if ext == ".md":
            return "text/markdown"
        return "application/octet-stream"
