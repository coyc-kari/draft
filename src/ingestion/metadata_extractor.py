import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text[:2000])
    except Exception:
        # Heuristic fallback: count Cyrillic chars
        cyrillic = sum(1 for c in text[:500] if "Ѐ" <= c <= "ӿ")
        return "ru" if cyrillic / max(len(text[:500]), 1) > 0.1 else "en"


def _sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class MetadataExtractor:
    """
    Normalises raw scraper/parser output into a consistent metadata dict,
    computes content hash and detects language.
    """
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_for_page(self, page) -> dict:
        """
        Enrich a ScrapedPage's raw metadata dict with hash and language.
        Returns a new merged dict (does not mutate page.metadata).
        """
        meta = dict(page.metadata)
        text: str = page.text or ""

        meta["language"] = _detect_language(text)
        meta["content_hash"] = _sha256(text)
        meta.setdefault("temporal", {})["content_hash"] = meta["content_hash"]
        return meta

    def extract_for_file(
        self,
        file_path: Path,
        text: str,
        title: str,
        mime_type: str,
    ) -> dict:
        """
        Build a metadata dict for a locally-parsed document (PDF / DOCX / TXT).
        """
        path = Path(file_path)
        scraped_at = datetime.now(timezone.utc).isoformat()
        content_hash = _sha256(text)
        language = _detect_language(text)

        ext = path.suffix.lower().lstrip(".")
        page_type = self._ext_to_page_type(ext)

        return {
            "source": {
                "url": path.as_uri(),
                "domain": "local",
                "page_type": page_type,
                "section": path.parent.name,
                "subsection": None,
                "breadcrumb": [],
                "file_name": path.name,
                "mime_type": mime_type,
            },
            "content": {
                "title": title,
                "language": language,
                "has_accordions": False,
                "has_tables": False,
                "has_links": False,
                "link_count": 0,
                "char_count": len(text),
                "word_count": len(text.split()),
            },
            "audience": {
                "target": ["general"],
                "campus": ["all"],
                "program_level": ["all"],
            },
            "temporal": {
                "scraped_at": scraped_at,
                "page_last_modified": None,
                "content_hash": content_hash,
                "is_stale": False,
            },
            "language": language,
            "content_hash": content_hash,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ext_to_page_type(ext: str) -> str:
        mapping = {"pdf": "document", "docx": "document", "txt": "text", "md": "text"}
        return mapping.get(ext, "other")
