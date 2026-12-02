"""Collect public University of Houston web pages into a JSONL file of {url, title, fetched_at, text}.

Only hosts ending in the allowed domain (uh.edu) are fetched, robots.txt is respected, and requests are
spaced out so the crawl is polite. PDFs and non-HTML responses are skipped.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

USER_AGENT = "UH-HRI-ReceptionistRobot/0.1 (course research project; contact: project team)"
DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "form", "svg", "iframe", "aside"]
BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "dt", "dd", "address", "caption"]


def is_allowed_host(url: str, allowed_domain: str = "uh.edu") -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == allowed_domain or host.endswith("." + allowed_domain)


def normalize_url(url: str) -> str:
    """Compare UH URLs loosely: ignore scheme, a leading www., index.php/index, and trailing slashes."""
    p = urlparse((url or "").strip())
    host = (p.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    path = re.sub(r"/index(\.php|\.html?)?$", "", p.path.rstrip("/")).rstrip("/")
    return f"{host}{path}".lower()


def extract_text(html: str) -> tuple[str, str]:
    """Return (title, main text) with one block element per line."""
    soup = BeautifulSoup(html, "lxml") if _has_lxml() else BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "").strip()
    for tag in soup(DROP_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find(id="content") or soup.body or soup
    lines: list[str] = []
    for el in root.find_all(BLOCK_TAGS):
        if el.find(BLOCK_TAGS):          # skip containers whose children are also block elements
            continue
        t = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(t) >= 3:
            lines.append(t)
    text = "\n".join(dict.fromkeys(lines))  # de-duplicate while keeping order
    h1 = root.find("h1")
    if h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)
    return title, text


def _has_lxml() -> bool:
    try:
        import lxml  # noqa: F401
        return True
    except ImportError:
        return False


class Scraper:
    def __init__(self, allowed_domain: str = "uh.edu", delay_s: float = 1.0, timeout_s: float = 20.0):
        self.allowed_domain = allowed_domain
        self.delay_s = delay_s
        self.timeout_s = timeout_s
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._robots: dict[str, Optional[robotparser.RobotFileParser]] = {}
        self._last = 0.0

    def _can_fetch(self, url: str) -> bool:
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            rp = robotparser.RobotFileParser()
            try:
                r = self.session.get(base + "/robots.txt", timeout=self.timeout_s)
                rp.parse(r.text.splitlines() if r.ok else [])
                self._robots[base] = rp
            except requests.RequestException:
                self._robots[base] = None  # unreachable robots.txt: be permissive but still polite
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(USER_AGENT, url)

    def fetch(self, url: str) -> Optional[tuple[str, str]]:
        """Return (html, final_url) or None."""
        if not is_allowed_host(url, self.allowed_domain) or not self._can_fetch(url):
            return None
        wait = self.delay_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        try:
            r = self.session.get(url, timeout=self.timeout_s)
        except requests.RequestException as e:
            print(f"  ! {url}: {e}")
            return None
        if not r.ok or "text/html" not in r.headers.get("Content-Type", ""):
            return None
        if not is_allowed_host(r.url, self.allowed_domain):
            return None
        return r.text, r.url

    def crawl(self, seeds: Iterable[str], follow_links: bool = False, max_pages: int = 300,
              same_prefix: bool = True) -> list[dict]:
        seeds = [urldefrag(s.strip())[0] for s in seeds if s.strip() and not s.startswith("#")]
        prefixes = [s.rsplit("/", 1)[0] + "/" for s in seeds]
        queue, seen, pages = deque(seeds), set(seeds), []
        while queue and len(pages) < max_pages:
            url = queue.popleft()
            got = self.fetch(url)
            if not got:
                continue
            html, final = got
            title, text = extract_text(html)
            if len(text) < 80:
                continue
            pages.append({"url": final, "title": title, "text": text,
                          "fetched_at": datetime.now(timezone.utc).date().isoformat()})
            print(f"  + {final} ({len(text)} chars)")
            if follow_links:
                for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
                    link = urldefrag(urljoin(final, a["href"]))[0]
                    if link in seen or not is_allowed_host(link, self.allowed_domain):
                        continue
                    if link.lower().endswith((".pdf", ".jpg", ".png", ".zip", ".docx", ".xlsx", ".pptx")):
                        continue
                    if same_prefix and not any(link.startswith(p) for p in prefixes):
                        continue
                    seen.add(link)
                    queue.append(link)
        return pages


def read_pages(paths: Iterable[str | Path], allowed_domain: str = "uh.edu") -> list[dict]:
    """Load page JSONL files, keeping only UH pages and de-duplicating by URL (later files win)."""
    by_url: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if is_allowed_host(rec["url"], allowed_domain):
                key = rec.get("id") or rec["url"]
                by_url[key] = rec
    return list(by_url.values())


def write_jsonl(records: Iterable[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")