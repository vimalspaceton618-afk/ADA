"""Restricted read-only public-source retrieval for research workflows."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import re
from typing import Iterable, List, Set
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .tools import Tool, ToolResult


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._ignored = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._ignored += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._ignored:
            self._ignored -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored:
            text = re.sub(r"\s+", " ", data).strip()
            if text:
                self.parts.append(text)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirects are disabled for controlled research fetching")


@dataclass
class FetchedDocument:
    url: str
    text: str
    content_type: str
    status_code: int


class PublicWebFetcher:
    """Fetch public pages from an explicit research-domain allowlist."""

    DEFAULT_DOMAINS = {
        "arxiv.org",
        "export.arxiv.org",
        "pubmed.ncbi.nlm.nih.gov",
        "eutils.ncbi.nlm.nih.gov",
        "api.crossref.org",
        "doi.org",
    }

    def __init__(
        self,
        allowed_domains: Iterable[str] | None = None,
        timeout_seconds: float = 10.0,
        max_bytes: int = 2_000_000,
    ) -> None:
        self.allowed_domains: Set[str] = {
            domain.lower().strip().lstrip(".")
            for domain in (allowed_domains or self.DEFAULT_DOMAINS)
        }
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 30.0))
        self.max_bytes = max(1024, min(int(max_bytes), 10_000_000))

    def fetch(self, url: str) -> FetchedDocument:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("only http and https URLs are allowed")
        if parsed.username or parsed.password:
            raise ValueError("URLs with credentials are not allowed")
        if parsed.port not in {None, 80, 443}:
            raise ValueError("non-standard ports are not allowed")
        if not self._allowed_host(host):
            raise ValueError(f"host is not in the research allowlist: {host}")
        request = Request(
            url,
            headers={"User-Agent": "TARS-Research/0.1 (read-only; contact owner)"},
            method="GET",
        )
        try:
            opener = build_opener(_NoRedirect)
            with opener.open(request, timeout=self.timeout_seconds) as response:
                raw = response.read(self.max_bytes + 1)
                if len(raw) > self.max_bytes:
                    raise ValueError("response exceeds the configured byte limit")
                content_type = response.headers.get_content_type()
                charset = response.headers.get_content_charset() or "utf-8"
                decoded = raw.decode(charset, errors="replace")
                text = self._to_text(decoded, content_type)
                return FetchedDocument(
                    url=url,
                    text=text,
                    content_type=content_type,
                    status_code=int(response.status),
                )
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"public fetch failed: {exc}") from exc

    def _allowed_host(self, host: str) -> bool:
        return any(host == domain or host.endswith("." + domain) for domain in self.allowed_domains)

    @staticmethod
    def _to_text(content: str, content_type: str) -> str:
        if content_type in {"text/html", "application/xhtml+xml"}:
            parser = _TextExtractor()
            parser.feed(content)
            return "\n".join(parser.parts)
        return content


class WebFetchTool(Tool):
    name = "web_fetch"

    def __init__(self, fetcher: PublicWebFetcher | None = None) -> None:
        self.fetcher = fetcher or PublicWebFetcher()

    def run(self, arguments: dict) -> ToolResult:
        try:
            document = self.fetcher.fetch(str(arguments.get("url", "")))
            return ToolResult(
                tool=self.name,
                status="ok",
                output={
                    "url": document.url,
                    "text": document.text,
                    "content_type": document.content_type,
                    "status_code": document.status_code,
                },
                metadata={"network": "read_only", "allowlist": sorted(self.fetcher.allowed_domains)},
            )
        except Exception as exc:
            return ToolResult(
                tool=self.name,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                metadata={"network": "read_only"},
            )
