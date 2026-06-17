#!/usr/bin/env python3
"""Patch yx_ablation: B3 css_snippet 不再按 defect_type 过滤属性。"""

from __future__ import annotations

from pathlib import Path

TARGET = Path("/root/yx_ablation/backend/app/services/finetuned_adapter.py")

OLD = '''    def _build_css_snippet_from_cache(self, target_node: DOMNode, defect_type: str, render_artifact: RenderArtifact) -> str:
        """从缓存的 css_rules 中为指定节点生成 css_snippet（与训练逻辑一致）"""
        path = target_node.path
        rules = render_artifact.css_rules.get(path, [])
        if not rules:
            return ""

        # 候选属性集（与训练时一致）
        CANDIDATE_PROPS = {
            "layout": ["flex-direction", "justify-content", "align-items", "margin", "padding", "gap"],
            "style": ["color", "background-color", "font-size", "font-weight", "opacity"],
            "size": ["width", "height", "min-width", "min-height", "max-width", "max-height", "overflow"],
            "stacking": ["z-index", "position", "top", "left", "right", "bottom"],
        }
        allowed = CANDIDATE_PROPS.get(defect_type, [])

        # 按文档顺序合并规则（后出现的覆盖前者）
        merged = {}
        for rule in rules:
            decls = rule.get("declarations", "")
            if isinstance(decls, list):
                decls = " ".join(decls)
            for part in decls.split(';'):
                if ':' not in part:
                    continue
                prop, val = part.split(':', 1)
                prop = prop.strip()
                if prop not in allowed:
                    continue
                merged[prop] = val.strip()
        if not merged:
            return ""

        # 使用最后一条匹配规则的选择器作为 snippet 的选择器
        last_selector = rules[-1]["selector"]
        snippet = f"{last_selector} {{ " + " ".join(f"{p}: {v};" for p, v in merged.items()) + " }}"
        if len(snippet) > 2000:
            snippet = snippet[:2000]
        return snippet'''

NEW = '''    def _build_css_snippet_from_cache(self, target_node: DOMNode, defect_type: str, render_artifact: RenderArtifact) -> str:
        """从 css_rules 缓存构造 B3 css_snippet。

        Pipeline 中 B2 为 vision_only_no_type，不输出 defect_type。不按类型过滤属性，
        将目标元素的全部 CSS 声明交给 B3，由其从 candidates 中选择 property（与 L1 评测一致）。
        """
        _ = defect_type
        path = target_node.path
        rules = render_artifact.css_rules.get(path, [])
        if not rules:
            return ""

        merged: dict[str, str] = {}
        for rule in rules:
            decls = rule.get("declarations", "")
            if isinstance(decls, list):
                decls = " ".join(decls)
            for part in str(decls).split(";"):
                if ":" not in part:
                    continue
                prop, val = part.split(":", 1)
                prop = prop.strip()
                if not prop:
                    continue
                merged[prop] = val.strip()
        if not merged:
            return ""

        last_selector = rules[-1]["selector"]
        snippet = f"{last_selector} {{ " + " ".join(f"{p}: {v};" for p, v in merged.items()) + " }}"
        if len(snippet) > 2000:
            snippet = snippet[:2000]
        return snippet'''


def main() -> int:
    text = TARGET.read_text(encoding="utf-8")
    if OLD not in text:
        if NEW.split("\n")[1] in text:
            print("already patched")
            return 0
        raise SystemExit("class method block not found")
    text = text.replace(OLD, NEW, 1)

    marker = "\ndef _build_css_snippet_from_cache(self, target_node: DOMNode, defect_type: str, render_artifact: RenderArtifact) -> str:\n"
    idx = text.find(marker)
    if idx != -1:
        text = text[:idx].rstrip() + "\n"

    TARGET.write_text(text, encoding="utf-8")
    print(f"patched {TARGET} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
