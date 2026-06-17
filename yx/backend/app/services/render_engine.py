from __future__ import annotations

import asyncio
import base64

from playwright.sync_api import sync_playwright

from backend.app.schemas import DOMNode, RenderArtifact, Viewport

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


class PlaywrightRenderEngine:
    async def render(self, code: str, viewport: Viewport) -> RenderArtifact:
        return await self._render_internal(code, viewport, annotations={})

    async def render_with_annotations(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> RenderArtifact:
        return await self._render_internal(code, viewport, annotations=annotations)

    async def _render_internal(self, code: str, viewport: Viewport, annotations: dict[str, str]) -> RenderArtifact:
        raw_root, screenshot = await asyncio.to_thread(
            _render_sync,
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
        )


def _render_sync(code: str, viewport: Viewport, annotations: dict[str, str]) -> tuple[dict, bytes]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": viewport.width, "height": viewport.height})
            page.set_content(code, wait_until="load")
            page.add_style_tag(content=FREEZE_STYLE)
            page.wait_for_timeout(80)

            raw_root = page.evaluate(DOM_EXTRACTION_SCRIPT)
            if raw_root is None:
                raise RuntimeError("Failed to extract DOM tree from rendered page.")

            if annotations:
                page.evaluate(
                    """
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
                    """,
                    annotations,
                )
                page.wait_for_timeout(50)

            screenshot = page.screenshot(type="png", animations="disabled")
            return raw_root, screenshot
        finally:
            browser.close()


def _flatten_dom_tree(root: DOMNode) -> list[DOMNode]:
    nodes: list[DOMNode] = []

    def visit(node: DOMNode) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    visit(root)
    return nodes
