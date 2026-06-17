from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import threading
from typing import Any, Callable, TypeVar

from playwright.sync_api import Browser, Page, Playwright, sync_playwright

from backend.app.schemas import DOMNode, RenderArtifact, Viewport

T = TypeVar("T")

FREEZE_STYLE = """
*, *::before, *::after {
  animation: none !important;
  transition: none !important;
  caret-color: transparent !important;
}
html {
  scroll-behavior: auto !important;
}
"""

DOM_EXTRACTION_SCRIPT = """
() => {
  const toPath = (element) => {
    if (element === document.body) {
      return "body";
    }
    const parent = element.parentElement;
    if (!parent) {
      return element.tagName.toLowerCase();
    }
    const tag = element.tagName.toLowerCase();
    const siblings = Array.from(parent.children).filter((node) => node.tagName === element.tagName);
    const index = siblings.indexOf(element) + 1;
    return `${toPath(parent)} > ${tag}:nth-of-type(${index})`;
  };

  const collect = (element) => {
    const rect = element.getBoundingClientRect();
    const path = toPath(element);
    element.dataset.visualfixPath = path;

    const children = Array.from(element.children)
      .map((child) => collect(child))
      .filter(Boolean);

    if (rect.width <= 0 || rect.height <= 0) {
      return null;
    }

    return {
      path,
      tag_name: element.tagName.toLowerCase(),
      id_attr: element.id || null,
      classes: Array.from(element.classList),
      text_preview: (element.innerText || "").replace(/\\s+/g, " ").trim().slice(0, 120),
      bbox: {
        x1: Number(rect.left.toFixed(2)),
        y1: Number(rect.top.toFixed(2)),
        x2: Number((rect.left + rect.width).toFixed(2)),
        y2: Number((rect.top + rect.height).toFixed(2))
      },
      is_container: children.length > 0,
      children
    };
  };

  return collect(document.body);
}
"""

ANNOTATION_SCRIPT = """
(annotationMap) => {
  Object.entries(annotationMap).forEach(([path, color]) => {
    const selector = `[data-visualfix-path="${CSS.escape(path)}"]`;
    const node = document.querySelector(selector);
    if (!node) return;
    node.style.outline = `3px solid ${color}`;
    node.style.outlineOffset = "-1px";
    node.style.boxShadow = `0 0 0 2px ${color} inset`;
  });
}
"""

CSS_RULES_SCRIPT = """
() => {
    const result = {};
    for (const sheet of document.styleSheets) {
        try {
            const rules = sheet.cssRules || sheet.rules;
            for (const rule of rules) {
                if (rule.type !== 1) continue;
                const selector = rule.selectorText;
                const elements = document.querySelectorAll(selector);
                for (const el of elements) {
                    const path = el.dataset.visualfixPath;
                    if (!path) continue;
                    const declarations = [];
                    for (let i = 0; i < rule.style.length; i++) {
                        const prop = rule.style[i];
                        const value = rule.style.getPropertyValue(prop);
                        const important = rule.style.getPropertyPriority(prop) === 'important' ? ' !important' : '';
                        declarations.push(`${prop}: ${value}${important};`);
                    }
                    if (declarations.length === 0) continue;
                    if (!result[path]) result[path] = [];
                    result[path].push({
                        selector: selector,
                        declarations: declarations.join(' ')
                    });
                }
            }
        } catch(e) {
        }
    }
    return result;
}
"""

# Playwright sync API is greenlet-bound: all calls must run on ONE dedicated thread.
_PW_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_PW_EXECUTOR_LOCK = threading.Lock()


def _playwright_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _PW_EXECUTOR
    with _PW_EXECUTOR_LOCK:
        if _PW_EXECUTOR is None:
            _PW_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="playwright-sync",
            )
        return _PW_EXECUTOR


async def _run_on_playwright_thread(func: Callable[..., T], *args: Any) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_playwright_executor(), func, *args)


def _shutdown_playwright_executor() -> None:
    global _PW_EXECUTOR
    with _PW_EXECUTOR_LOCK:
        if _PW_EXECUTOR is not None:
            _PW_EXECUTOR.shutdown(wait=True, cancel_futures=False)
            _PW_EXECUTOR = None


class _ReusablePlaywrightSession:
    """Single browser + page reused across batch renders (sync API, thread-confined)."""

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None
        self._viewport: tuple[int, int] | None = None
        self._render_count = 0

    @property
    def render_count(self) -> int:
        return self._render_count

    def start(self) -> None:
        if self._browser is not None:
            return
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        print("[render_engine] reusable browser started (dedicated thread)", flush=True)

    def close(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            except Exception:
                pass
            self._page = None
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        self._viewport = None
        print(f"[render_engine] reusable browser closed (renders={self._render_count})", flush=True)

    def _ensure_page(self, viewport: Viewport) -> Page:
        if self._browser is None:
            raise RuntimeError("Playwright session not started")
        key = (viewport.width, viewport.height)
        if self._page is None or self._viewport != key:
            if self._page is not None:
                self._page.close()
            self._page = self._browser.new_page(viewport={"width": viewport.width, "height": viewport.height})
            self._page.set_default_timeout(60_000)
            self._page.set_default_navigation_timeout(60_000)
            self._viewport = key
        return self._page

    def render_page(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> tuple[dict, bytes, dict]:
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                if attempt > 0:
                    if self._page is not None:
                        self._page.close()
                        self._page = None
                    print("[render_engine] DOM extract retry with fresh page", flush=True)
                return self._render_once(code, viewport, annotations)
            except RuntimeError as exc:
                last_err = exc
                if attempt == 0 and "Failed to extract DOM tree" in str(exc):
                    continue
                raise
        raise last_err or RuntimeError("render_page failed")

    def _render_once(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> tuple[dict, bytes, dict]:
        page = self._ensure_page(viewport)
        try:
            page.set_content(code, wait_until="load", timeout=60_000)
        except Exception:
            page.set_content(code, wait_until="domcontentloaded", timeout=60_000)
        page.add_style_tag(content=FREEZE_STYLE)
        page.wait_for_timeout(80)

        raw_root = page.evaluate(DOM_EXTRACTION_SCRIPT)
        if raw_root is None:
            raise RuntimeError("Failed to extract DOM tree from rendered page.")

        if annotations:
            page.evaluate(ANNOTATION_SCRIPT, annotations)
            page.wait_for_timeout(50)

        css_rules_map = page.evaluate(CSS_RULES_SCRIPT)
        screenshot = page.screenshot(type="png", animations="disabled")
        self._render_count += 1
        return raw_root, screenshot, css_rules_map


class PlaywrightRenderEngine:
    def __init__(self, *, reuse_browser: bool = True) -> None:
        self._reuse_browser = reuse_browser
        self._session: _ReusablePlaywrightSession | None = None

    async def start(self) -> None:
        if not self._reuse_browser or self._session is not None:
            return
        session = _ReusablePlaywrightSession()
        await _run_on_playwright_thread(session.start)
        self._session = session

    async def close(self) -> None:
        if self._session is not None:
            session = self._session
            self._session = None
            await _run_on_playwright_thread(session.close)
        _shutdown_playwright_executor()

    async def render(self, code: str, viewport: Viewport) -> RenderArtifact:
        return await self._render_internal(code, viewport, annotations={})

    async def render_with_annotations(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> RenderArtifact:
        return await self._render_internal(code, viewport, annotations=annotations)

    async def _render_internal(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> RenderArtifact:
        if self._session is not None:
            raw_root, screenshot, css_rules_map = await _run_on_playwright_thread(
                self._session.render_page,
                code,
                viewport,
                annotations,
            )
        else:
            raw_root, screenshot, css_rules_map = await _run_on_playwright_thread(
                _render_sync_ephemeral,
                code,
                viewport,
                annotations,
            )

        root = DOMNode.model_validate(raw_root)
        return RenderArtifact(
            screenshot_base64=base64.b64encode(screenshot).decode("utf-8"),
            viewport=viewport,
            root=root,
            flat_nodes=_flatten_dom_tree(root),
            css_rules=css_rules_map,
        )


def _render_sync_ephemeral(code: str, viewport: Viewport, annotations: dict[str, str]) -> tuple[dict, bytes, dict]:
    session = _ReusablePlaywrightSession()
    session.start()
    try:
        return session.render_page(code, viewport, annotations)
    finally:
        session.close()


def _flatten_dom_tree(root: DOMNode) -> list[DOMNode]:
    nodes: list[DOMNode] = []

    def visit(node: DOMNode) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    visit(root)
    return nodes
