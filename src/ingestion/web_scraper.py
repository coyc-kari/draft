import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

BASE_URL = "https://www.hse.ru"

PAGE_TYPE_MAP = {
    r"^/studyspravka/": "handbook",
    r"^/ma/":           "master_program",
    r"^/ba/":           "bachelor_program",
    r"^/deprog/":       "academic_office",
    r"^/org/":          "department",
    r"^/science/":      "research",
}

AUDIENCE_PATTERNS = {
    "students":   [r"/studyspravka/(?!handbook/studyspravka_tch)", r"/student"],
    "teachers":   [r"/studyspravka/handbook/studyspravka_tch"],
    "applicants": [r"/admission/", r"/abitur"],
    "staff":      [r"/staff/"],
}

PROGRAM_LEVEL_MAP = {
    "master":     [r"^/ma/", r"магистр"],
    "bachelor":   [r"^/ba/", r"бакалавр"],
    "specialist": [r"специалитет"],
}

CONTENT_SELECTORS = [
    # HSE-specific (verified against live pages)
    "div.post__text",
    "div.post__content",
    "div.post.post_single",
    "div.content__inner",
    # Generic fallbacks from ТЗ
    "article.content-wrapper",
    "div.articleArea",
    "div.article__text",
    "div.page-main-content",
    "div[itemprop='articleBody']",
    "main article",
]

REMOVE_SELECTORS = [
    # Standard structural noise
    "header", "footer", "nav", "aside",
    ".breadcrumb", ".sidebar", ".menu",
    # Cookie/GDPR banners
    "[class*='cookie']", "[class*='Cookie']",
    # Sharing / social
    ".share-buttons", ".social-links",
    # Accessibility toggles
    ".print-version", ".vision-version",
    "[class*='vision']", "[class*='accessibility']",
    # Inline code/styles
    "script", "style", "noscript",
    # Screen-reader-only / decorative
    "[aria-hidden='true']",
    # HSE-specific navigation noise
    "noindex",
    "[class*='b-header']", "[class*='hse-header']",
    "[class*='hse-footer']", "[class*='hse-nav']",
    "[class*='top-line']", "[class*='search-block']",
    "[class*='menu_links']", "[class*='lang-switcher']",
]

SHORT_ANCHORS = {
    "здесь", "тут", "ссылке", "по ссылке", "скачать",
    "here", "link", "download", "подробнее", "далее",
}

BOILERPLATE_PATTERNS = [
    r"В старых версиях браузеров.+?браузером\.",
    r"Мы используем файлы cookies.+?браузера\.",
    r"Версия для слабовидящих",
    r"Обычная версия сайта",
    r"Расширенный поиск по сайту",
]

UNINFORMATIVE_ALT = re.compile(
    r"^(иконка|фото|изображение|картинка|логотип|icon|photo|image|logo|banner|pic)$",
    re.IGNORECASE,
)


@dataclass
class ScrapedPage:
    url: str
    title: str
    text: str
    links: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class HSEScraper:
    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: int = 30,
        retry_count: int = 2,
        max_retries: Optional[int] = None,
        retry_delay: float = 5.0,
        rate_limit_delay: float = 1.0,
    ):
        self.base_url = base_url
        self.timeout = timeout
        # Backward compatibility with older notebook parameter name.
        self.retry_count = max_retries if max_retries is not None else retry_count
        self.retry_delay = retry_delay
        self.rate_limit_delay = rate_limit_delay
        self.headers = {
            "User-Agent": "Mozilla/5.0 (compatible; HSE-RAG-Bot/1.0)",
            "Accept-Language": "ru-RU,ru;q=0.9",
        }

    def scrape(self, url: str) -> Optional[ScrapedPage]:
        try:
            html, http_headers = self._fetch_html(url)
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", url, exc)
            return None

        soup = BeautifulSoup(html, "lxml")

        # Resolve canonical URL if available
        canonical = soup.find("link", rel="canonical")
        if canonical and canonical.get("href"):
            url = canonical["href"]

        content_block = self._find_content_block(soup)
        if content_block is None:
            logger.warning("Content block not found for %s, falling back to body", url)
            content_block = soup.find("body") or soup

        self._remove_noise(content_block)
        self._expand_accordions(content_block)

        links = self._collect_links(content_block)
        self._transform_links_in_text(content_block)

        raw_text = self._extract_text(content_block)
        text = self._normalize(raw_text)

        if not text:
            logger.error("Empty text after normalization for %s", url)
            return None

        metadata = self._extract_metadata(url, soup, text, links, http_headers)
        title = metadata["content"]["title"]

        char_count = metadata["content"]["char_count"]
        has_accordions = metadata["content"]["has_accordions"]
        if has_accordions and char_count < 200:
            logger.warning(
                "Suspiciously short text (%d chars) with accordions on %s — "
                "accordion may not have expanded",
                char_count, url,
            )

        return ScrapedPage(url=url, title=title, text=text, links=links, metadata=metadata)

    def scrape_many(self, urls: list[str]) -> list[ScrapedPage]:
        results = []
        for url in urls:
            page = self.scrape(url)
            if page:
                results.append(page)
            time.sleep(self.rate_limit_delay)
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_html(self, url: str) -> tuple[str, dict]:
        last_exc: Exception = RuntimeError("No attempts made")
        for attempt in range(self.retry_count + 1):
            try:
                with httpx.Client(
                    headers=self.headers,
                    timeout=self.timeout,
                    follow_redirects=True,
                ) as client:
                    response = client.get(url)
                response.raise_for_status()
                return response.text, dict(response.headers)
            except httpx.HTTPStatusError as exc:
                logger.warning("HTTP %s for %s", exc.response.status_code, url)
                if exc.response.status_code in (404, 403):
                    raise
                last_exc = exc
            except Exception as exc:
                last_exc = exc
            if attempt < self.retry_count:
                logger.debug("Retrying %s in %s s", url, self.retry_delay)
                time.sleep(self.retry_delay)
        raise last_exc

    def _find_content_block(self, soup: BeautifulSoup) -> Optional[Tag]:
        for selector in CONTENT_SELECTORS:
            tag = soup.select_one(selector)
            if tag:
                return tag

        # Fallback: <main> without nav/header/footer
        main = soup.find("main")
        if main:
            return main
        return None

    def _remove_noise(self, block: Tag) -> None:
        for selector in REMOVE_SELECTORS:
            for tag in block.select(selector):
                tag.decompose()

    def _expand_accordions(self, block: Tag) -> None:
        for tag in block.find_all(True):
            # style="display:none"
            style = tag.get("style", "")
            if "display:none" in style.replace(" ", "") or "display: none" in style:
                new_style = re.sub(
                    r"display\s*:\s*none\s*;?", "", style, flags=re.IGNORECASE
                ).strip()
                tag["style"] = new_style

            # hidden attribute
            if tag.has_attr("hidden"):
                del tag["hidden"]

            # Bootstrap collapse without "show"
            classes = tag.get("class", [])
            if isinstance(classes, list) and "collapse" in classes and "show" not in classes:
                tag["class"] = [c for c in classes if c != "collapse"] + ["show"]

            # Native <details>
            if tag.name == "details" and not tag.get("open"):
                tag["open"] = True

            # aria-expanded="false"
            if tag.get("aria-expanded") == "false":
                tag["aria-expanded"] = "true"

    def _collect_links(self, block: Tag) -> list[dict]:
        seen: set[str] = set()
        links: list[dict] = []
        for a in block.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue
            absolute = urljoin(self.base_url, href)
            if absolute not in seen:
                seen.add(absolute)
                links.append({"text": a.get_text(strip=True), "url": absolute})
        return links

    def _transform_links_in_text(self, block: Tag) -> None:
        for a in block.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue
            absolute = urljoin(self.base_url, href)
            anchor = a.get_text(strip=True)
            if not anchor or anchor.lower() in SHORT_ANCHORS:
                replacement = absolute
            else:
                replacement = f"{anchor} {absolute}"
            a.replace_with(replacement)

    def _extract_text(self, block: Tag) -> str:
        parts: list[str] = []
        self._walk(block, parts)
        return "\n".join(parts)

    def _walk(self, tag: Tag, parts: list[str]) -> None:
        if not isinstance(tag, Tag):
            text = str(tag).strip()
            if text:
                parts.append(text)
            return

        name = tag.name

        if name in ("script", "style", "noscript", "noindex"):
            return

        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = tag.get_text(" ", strip=True)
            if text:
                parts.append("")
                parts.append(text)
                parts.append("")
            return

        if name == "p":
            # HSE foldable_control acts as a section heading — format as such
            classes = tag.get("class", [])
            is_heading = any(
                re.search(r"foldable_control|foldable_block_h\d", c) for c in classes
            )
            text = tag.get_text(" ", strip=True)
            if text:
                if is_heading:
                    parts.append("")
                    parts.append(text)
                    parts.append("")
                else:
                    parts.append(text)
            return

        if name in ("ul", "ol"):
            self._walk_list(tag, parts, ordered=(name == "ol"))
            return

        if name == "table":
            parts.append(self._table_to_text(tag))
            return

        if name == "br":
            parts.append("")
            return

        if name == "img":
            alt = tag.get("alt", "").strip()
            if alt and not UNINFORMATIVE_ALT.match(alt):
                parts.append(alt)
            return

        for child in tag.children:
            self._walk(child, parts)

    def _walk_list(self, tag: Tag, parts: list[str], ordered: bool, depth: int = 0) -> None:
        counter = 1
        for li in tag.find_all("li", recursive=False):
            indent = "  " * depth
            prefix = f"{counter}." if ordered else "-"
            # Extract direct text (not nested lists)
            text_parts: list[str] = []
            nested_lists: list[Tag] = []
            for child in li.children:
                if isinstance(child, Tag) and child.name in ("ul", "ol"):
                    nested_lists.append(child)
                else:
                    chunk = child.get_text(" ", strip=True) if isinstance(child, Tag) else str(child).strip()
                    if chunk:
                        text_parts.append(chunk)
            direct_text = " ".join(text_parts).strip()
            if direct_text:
                parts.append(f"{indent}{prefix} {direct_text}")
            for nested in nested_lists:
                self._walk_list(nested, parts, ordered=(nested.name == "ol"), depth=depth + 1)
            counter += 1

    def _table_to_text(self, table: Tag) -> str:
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            rows.append(" | ".join(cells))
        return "\n".join(rows)

    def _normalize(self, text: str) -> str:
        for pattern in BOILERPLATE_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.DOTALL)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        # Strip only horizontal whitespace (spaces/tabs) from line edges — never \n
        text = re.sub(r"^[ \t]+|[ \t]+$", "", text, flags=re.MULTILINE)
        # Collapse runs of blank lines left after stripping
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _extract_metadata(
        self,
        url: str,
        soup: BeautifulSoup,
        text: str,
        links: list[dict],
        http_headers: dict,
    ) -> dict:
        path = urlparse(url).path

        page_type = _detect_page_type(path)
        path_parts = path.strip("/").split("/")
        section = path_parts[0] if path_parts else ""
        subsection = path_parts[1] if len(path_parts) > 1 else None
        breadcrumb = _extract_breadcrumb(soup)

        title = _extract_title(soup)
        html_tag = soup.find("html")
        language = html_tag.get("lang", "ru")[:2] if html_tag else "ru"
        has_accordions = bool(
            soup.find(class_=re.compile(r"spoiler|accordion|hse-accordion|foldable"))
            or soup.find("details")
        )
        has_tables = bool(soup.find("table"))
        link_count = len(links)

        target = _detect_audience(path)
        campus = _detect_campus(path, text)
        program_level = _detect_program_level(path, text)

        scraped_at = datetime.now(timezone.utc).isoformat()
        page_last_modified = _extract_last_modified(soup, http_headers)
        content_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()

        return {
            "source": {
                "url": url,
                "domain": urlparse(url).netloc,
                "page_type": page_type,
                "section": section,
                "subsection": subsection,
                "breadcrumb": breadcrumb,
            },
            "content": {
                "title": title,
                "language": language,
                "has_accordions": has_accordions,
                "has_tables": has_tables,
                "has_links": link_count > 0,
                "link_count": link_count,
                "char_count": len(text),
                "word_count": len(text.split()),
            },
            "audience": {
                "target": target,
                "campus": campus,
                "program_level": program_level,
            },
            "temporal": {
                "scraped_at": scraped_at,
                "page_last_modified": page_last_modified,
                "content_hash": content_hash,
                "is_stale": False,
            },
        }


# ------------------------------------------------------------------
# Module-level metadata helpers (also exported for reuse)
# ------------------------------------------------------------------

def _detect_page_type(path: str) -> str:
    for pattern, ptype in PAGE_TYPE_MAP.items():
        if re.match(pattern, path):
            return ptype
    return "other"


def _detect_audience(path: str) -> list[str]:
    result = [
        audience
        for audience, patterns in AUDIENCE_PATTERNS.items()
        if any(re.search(p, path) for p in patterns)
    ]
    return result or ["general"]


def _detect_campus(path: str, text: str) -> list[str]:
    combined = path + " " + text[:500]
    checks = [
        ("online",          r"/online/|онлайн"),
        ("moscow",          r"/mo/|москв"),
        ("spb",             r"/spb/|петербург"),
        ("nizhny_novgorod", r"/nn/|нижн"),
        ("perm",            r"/perm/|перм"),
    ]
    result = [
        name for name, pat in checks
        if re.search(pat, combined, re.IGNORECASE)
    ]
    return result or ["all"]


def _detect_program_level(path: str, text: str) -> list[str]:
    combined = path + " " + text[:500]
    result = [
        lvl for lvl, patterns in PROGRAM_LEVEL_MAP.items()
        if any(re.search(p, combined, re.IGNORECASE) for p in patterns)
    ]
    return result or ["all"]


def _extract_breadcrumb(soup: BeautifulSoup) -> list[str]:
    crumb = soup.find("ol", class_=re.compile(r"breadcrumb"))
    if not crumb:
        crumb = soup.find("nav", {"aria-label": re.compile(r"breadcrumb", re.I)})
    if crumb:
        return [li.get_text(strip=True) for li in crumb.find_all("li") if li.get_text(strip=True)]

    crumb_schema = soup.find(attrs={"itemtype": re.compile(r"BreadcrumbList")})
    if crumb_schema:
        return [
            i.get_text(strip=True)
            for i in crumb_schema.find_all(attrs={"itemprop": "name"})
        ]
    return []


def _extract_title(soup: BeautifulSoup) -> str:
    for selector in [
        lambda s: s.find("h1"),
        lambda s: s.find("title"),
        lambda s: s.find("meta", {"property": "og:title"}),
    ]:
        tag = selector(soup)
        if tag:
            return (tag.get("content") or tag.get_text()).strip()
    return ""


def _extract_last_modified(soup: BeautifulSoup, http_headers: dict) -> Optional[str]:
    raw = http_headers.get("Last-Modified") or http_headers.get("last-modified")
    if raw:
        try:
            return parsedate_to_datetime(raw).isoformat()
        except Exception:
            pass

    for prop in ("article:modified_time", "og:updated_time"):
        tag = soup.find("meta", {"property": prop})
        if tag and tag.get("content"):
            return tag["content"]

    tag = soup.find(attrs={"itemprop": "dateModified"})
    if tag:
        return tag.get("content") or tag.get_text(strip=True)

    return None


# ------------------------------------------------------------------
# Chunk metadata helper
# ------------------------------------------------------------------

CHUNK_INHERITED_FIELDS = [
    ("source", "url"),
    ("source", "page_type"),
    ("source", "section"),
    ("source", "breadcrumb"),
    ("content", "title"),
    ("content", "language"),
    ("audience", "target"),
    ("audience", "campus"),
    ("audience", "program_level"),
    ("temporal", "scraped_at"),
    ("temporal", "page_last_modified"),
    ("temporal", "content_hash"),
    ("temporal", "is_stale"),
]


def build_chunk_metadata(
    page_metadata: dict,
    chunk_index: int,
    chunk_total: int,
    chunk_text: str,
) -> dict:
    meta: dict = {}
    for group, field_name in CHUNK_INHERITED_FIELDS:
        meta[f"{group}.{field_name}"] = page_metadata.get(group, {}).get(field_name)

    char_count = len(chunk_text)
    position_ratio = chunk_index / max(chunk_total - 1, 1)
    if position_ratio <= 0.2:
        position = "start"
    elif position_ratio >= 0.8:
        position = "end"
    else:
        position = "middle"

    meta.update(
        {
            "chunk_index": chunk_index,
            "chunk_total": chunk_total,
            "chunk_char_count": char_count,
            "chunk_position": position,
        }
    )
    return meta
