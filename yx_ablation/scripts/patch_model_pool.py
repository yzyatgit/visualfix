#!/usr/bin/env python3
"""Inject model pool into finetuned_adapter + batch_pipeline_eval."""

from __future__ import annotations

from pathlib import Path

FA = Path("/root/yx_ablation/backend/app/services/finetuned_adapter.py")
BE = Path("/root/yx_ablation/scripts/batch_pipeline_eval.py")

RUN_LINE_OLD = '''    def run_line_fix_script(self, code: str, bug_image_b64: str, fine_image_b64: str) -> ParsedLineFix:
        with tempfile.TemporaryDirectory(prefix="visualfix-slot1-") as temp_dir:
            temp = Path(temp_dir)
            html_path = temp / "buggy.html"
            bug_path = temp / "bug.png"
            fine_path = temp / "fine.png"
            html_path.write_text(code, encoding="utf-8")
            write_base64_image(bug_image_b64, bug_path)
            write_base64_image(fine_image_b64, fine_path)

            result = run_script(
                python_bin=self.config.python_bin,
                script_path=self.config.inference_script_path,
                timeout_s=self.config.timeout_s,
                args=[
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--html-bug", str(html_path),
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--parse",
                ],
            )
            return parse_line_fix_output(result.stdout)'''

RUN_LINE_NEW = '''    def run_line_fix_script(self, code: str, bug_image_b64: str, fine_image_b64: str) -> ParsedLineFix:
        from backend.app.services.vlm_model_pool import get_vlm, infer_line_fix, use_model_pool

        if use_model_pool():
            loaded = get_vlm(
                base_model=self.config.base_model_path,
                adapter=self.config.adapter_path,
                image_max_pixels=self.config.image_max_pixels,
            )
            bug_png = _image_b64_to_png_bytes(bug_image_b64)
            fine_png = _image_b64_to_png_bytes(fine_image_b64)
            data = infer_line_fix(loaded, html_bug=code, bug_png=bug_png, fine_png=fine_png)
            return ParsedLineFix(
                error_type=str(data.get("type") or "unknown"),
                line_num=parse_int(data.get("line_num")),
                line_fix=str(data.get("line_fix") or "").rstrip(),
            )

        with tempfile.TemporaryDirectory(prefix="visualfix-slot1-") as temp_dir:
            temp = Path(temp_dir)
            html_path = temp / "buggy.html"
            bug_path = temp / "bug.png"
            fine_path = temp / "fine.png"
            html_path.write_text(code, encoding="utf-8")
            write_base64_image(bug_image_b64, bug_path)
            write_base64_image(fine_image_b64, fine_path)

            result = run_script(
                python_bin=self.config.python_bin,
                script_path=self.config.inference_script_path,
                timeout_s=self.config.timeout_s,
                args=[
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--html-bug", str(html_path),
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--parse",
                ],
            )
            return parse_line_fix_output(result.stdout)'''

RUN_B2_OLD = '''    def run_b2_script(
        self,
        outline_b64: str,
        refer_b64: str,
        candidates: list[TraceCandidate],
        depth: int,
        parent_selector: str,
    ) -> ParsedB2Localization:
        print("[DEBUG] run_b2_script called", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix="visualfix-slot2-") as temp_dir:
                temp = Path(temp_dir)
                outline_path = temp / "outline.png"
                refer_path = temp / "refer.png"
                write_base64_image(outline_b64, outline_path)
                write_base64_image(refer_b64, refer_path)

                colour_map = {c.color: c.path for c in candidates}
                colour_map_str = json.dumps(colour_map, ensure_ascii=False)
                print(f"[DEBUG] Passing colour map: {colour_map_str[:200]}")
                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-outline", str(outline_path),
                    "--image-refer", str(refer_path),
                    "--colour-map", colour_map_str,
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                print(f"[DEBUG] run_script returncode: {result.returncode}", flush=True)
                print(f"[DEBUG] run_script stdout: {result.stdout[:500]}", flush=True)  
                print(f"[DEBUG] run_script stderr: {result.stderr[:500]}", flush=True)
                parsed = parse_b2_output(result.stdout, candidates)
                print(f"[DEBUG] parsed result: {parsed}", flush=True)
                return parse_b2_output(result.stdout, candidates)
        except Exception as e:
                print(f"[ERROR] B2 script failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                return ParsedB2Localization(target_colour=None, drill="abort", defect_type=None)'''

RUN_B2_NEW = '''    def run_b2_script(
        self,
        outline_b64: str,
        refer_b64: str,
        candidates: list[TraceCandidate],
        depth: int,
        parent_selector: str,
    ) -> ParsedB2Localization:
        _ = depth, parent_selector
        from backend.app.services.vlm_model_pool import get_vlm, infer_b2_localize, use_model_pool

        colour_map = {c.color: c.path for c in candidates}
        try:
            if use_model_pool():
                loaded = get_vlm(
                    base_model=self.config.base_model_path,
                    adapter=self.config.adapter_path,
                    image_max_pixels=self.config.image_max_pixels,
                )
                data = infer_b2_localize(
                    loaded,
                    outline_png=_image_b64_to_png_bytes(outline_b64),
                    refer_png=_image_b64_to_png_bytes(refer_b64),
                    colour_map=colour_map,
                )
                return parse_b2_output(json.dumps(data, ensure_ascii=False), candidates)

            with tempfile.TemporaryDirectory(prefix="visualfix-slot2-") as temp_dir:
                temp = Path(temp_dir)
                outline_path = temp / "outline.png"
                refer_path = temp / "refer.png"
                write_base64_image(outline_b64, outline_path)
                write_base64_image(refer_b64, refer_path)
                colour_map_str = json.dumps(colour_map, ensure_ascii=False)
                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-outline", str(outline_path),
                    "--image-refer", str(refer_path),
                    "--colour-map", colour_map_str,
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                return parse_b2_output(result.stdout, candidates)
        except Exception as e:
            print(f"[ERROR] B2 inference failed: {e}", flush=True)
            return ParsedB2Localization(target_colour=None, drill="abort", defect_type=None)'''

RUN_B3_OLD = '''    def run_b3_script(
        self,
        bug_b64: str,
        fine_b64: str,
        defect_type: str,
        selector: str,
        css_block: str,
        candidates: list[str],
    ) -> ParsedB3Repair:
        try:
            with tempfile.TemporaryDirectory(prefix="visualfix-slot3-") as temp_dir:
                temp = Path(temp_dir)
                bug_path = temp / "bug.png"
                fine_path = temp / "fine.png"
                write_base64_image(bug_b64, bug_path)
                write_base64_image(fine_b64, fine_path)

                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--css-snippet", css_block,
                    "--candidates", json.dumps(candidates),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                return parse_b3_output(result.stdout)
        except Exception as e:
            print(f"[ERROR] B3 script failed: {e}", flush=True)
            return ParsedB3Repair(edits=[])'''

RUN_B3_NEW = '''    def run_b3_script(
        self,
        bug_b64: str,
        fine_b64: str,
        defect_type: str,
        selector: str,
        css_block: str,
        candidates: list[str],
    ) -> ParsedB3Repair:
        _ = defect_type, selector
        from backend.app.services.vlm_model_pool import get_vlm, infer_b3_repair, use_model_pool

        try:
            if use_model_pool():
                loaded = get_vlm(
                    base_model=self.config.base_model_path,
                    adapter=self.config.adapter_path,
                    image_max_pixels=self.config.image_max_pixels,
                )
                data = infer_b3_repair(
                    loaded,
                    bug_png=_image_b64_to_png_bytes(bug_b64),
                    fine_png=_image_b64_to_png_bytes(fine_b64),
                    css_snippet=css_block,
                    candidates=candidates,
                )
                return parse_b3_output(json.dumps(data, ensure_ascii=False))

            with tempfile.TemporaryDirectory(prefix="visualfix-slot3-") as temp_dir:
                temp = Path(temp_dir)
                bug_path = temp / "bug.png"
                fine_path = temp / "fine.png"
                write_base64_image(bug_b64, bug_path)
                write_base64_image(fine_b64, fine_path)
                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--css-snippet", css_block,
                    "--candidates", json.dumps(candidates),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                return parse_b3_output(result.stdout)
        except Exception as e:
            print(f"[ERROR] B3 inference failed: {e}", flush=True)
            return ParsedB3Repair(edits=[])'''

HELPER = '''

def _image_b64_to_png_bytes(data: str) -> bytes:
    import io
    image = decode_base64_image(data)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
'''

HELPER_ANCHOR = "def decode_base64_image(data: str) -> Image.Image:"

BATCH_INSERT_AFTER = '''async def _run_eval(cases: list[dict], k_values: list[int], compare_scheme_a: bool, *, force_mock: bool) -> dict:
    render_engine = PlaywrightRenderEngine()'''

BATCH_INSERT_NEW = '''def _warmup_model_pool(*, force_mock: bool) -> None:
    if force_mock:
        return
    from backend.app.services.vlm_model_pool import use_model_pool, warmup_env_slots

    if not use_model_pool():
        print("[batch] model pool disabled (VISUALFIX_USE_MODEL_POOL=0)", flush=True)
        return
    print("[batch] warming up VLM model pool (slot_1/2/3)...", flush=True)
    loaded = warmup_env_slots()
    print(f"[batch] model pool ready: {len(loaded)} adapter(s)", flush=True)


async def _run_eval(cases: list[dict], k_values: list[int], compare_scheme_a: bool, *, force_mock: bool) -> dict:
    _warmup_model_pool(force_mock=force_mock)
    render_engine = PlaywrightRenderEngine()'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        if new.split("\n")[2] in text or label in text and "use_model_pool" in text:
            print(f"skip {label}: already patched")
            return text
        raise SystemExit(f"block not found: {label}")
    return text.replace(old, new, 1)


def main() -> int:
    fa = FA.read_text(encoding="utf-8")
    fa = _replace_once(fa, RUN_LINE_OLD, RUN_LINE_NEW, "run_line_fix_script")
    fa = _replace_once(fa, RUN_B2_OLD, RUN_B2_NEW, "run_b2_script")
    fa = _replace_once(fa, RUN_B3_OLD, RUN_B3_NEW, "run_b3_script")
    if "def _image_b64_to_png_bytes" not in fa:
        idx = fa.find(HELPER_ANCHOR)
        if idx == -1:
            fa = fa.rstrip() + HELPER + "\n"
        else:
            end = fa.find("\ndef ", idx + 10)
            fa = (fa[:end] if end != -1 else fa.rstrip()) + HELPER + ("" if end == -1 else fa[end:])
    FA.write_text(fa, encoding="utf-8")
    print(f"patched {FA}")

    be = BE.read_text(encoding="utf-8")
    be = _replace_once(be, BATCH_INSERT_AFTER, BATCH_INSERT_NEW, "batch_warmup")
    BE.write_text(be, encoding="utf-8")
    print(f"patched {BE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
