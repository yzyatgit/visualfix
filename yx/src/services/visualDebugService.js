import { demoDiagnostics, demoReport } from "../data/demo";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export async function requestVisualDebugStream({ prompt, code, screenshots = [], strategy, onEvent }) {
  const payload = {
    prompt,
    code,
    screenshots,
    strategy,
  };

  try {
    const response = await fetch(`${API_BASE_URL}/api/visual-debug/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResult = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) {
          continue;
        }

        const event = JSON.parse(line);
        onEvent?.(event);
        if (event.type === "result") {
          finalResult = normalizeVisualDebugResult(event.payload, { prompt, screenshots, strategy });
        }
        if (event.type === "error") {
          throw new Error(event.payload?.message || "VisualFix stream failed.");
        }
      }
    }

    if (buffer.trim()) {
      const event = JSON.parse(buffer.trim());
      onEvent?.(event);
      if (event.type === "result") {
        finalResult = normalizeVisualDebugResult(event.payload, { prompt, screenshots, strategy });
      }
      if (event.type === "error") {
        throw new Error(event.payload?.message || "VisualFix stream failed.");
      }
    }

    if (finalResult) {
      return finalResult;
    }

    throw new Error("VisualFix stream ended without final result.");
  } catch (error) {
    emitFallbackSteps({ onEvent, error, strategy });
    return {
      diagnostics: [
        {
          title: "Fallback mode",
          body: "The frontend could not connect to the streaming backend, so it fell back to a local demo result.",
        },
        {
          title: "Current reason",
          body: error.message,
        },
      ],
      report: {
        ...demoReport,
        strategy: strategy === "end_to_end" ? "方案 A：端到端修复" : "方案 B：Pipeline",
        summary: `Current view is a fallback result because the backend stream was unavailable: ${error.message}`,
        validation: "fallback-mode",
      },
      artifacts: {
        initial_screenshot: null,
        repaired_screenshot: null,
      },
    };
  }
}

function normalizeVisualDebugResult(result, { prompt, screenshots, strategy }) {
  const diagnostics = Array.isArray(result.issues) && result.issues.length > 0 ? result.issues : demoDiagnostics;

  const report = result.report
    ? {
        ...demoReport,
        ...result.report,
      }
    : {
        ...demoReport,
        strategy: strategy === "end_to_end" ? "方案 A：端到端修复" : "方案 B：Pipeline",
        scenario: screenshots.length > 0 ? "Reference screenshot driven" : "Prompt only",
        validation: "completed",
        summary: `Task generated a placeholder result for prompt: ${prompt.slice(0, 28)}${prompt.length > 28 ? "..." : ""}`,
      };

  return {
    diagnostics,
    report,
    artifacts: result.artifacts || {},
  };
}

function emitFallbackSteps({ onEvent, error, strategy }) {
  const modeLabel = strategy === "end_to_end" ? "方案 A：端到端修复" : "方案 B：Pipeline";
  const details =
    strategy === "end_to_end"
      ? [
          ["render", "模块 1：渲染引擎", "done", "Fallback mode still provides a render placeholder."],
          ["locate", "模块 2：分层定位", "done", "End-to-end mode merges locate into the repair step."],
          ["fix", "模块 3：最小化修复", "done", "Fallback mode provides a demo patch result."],
          ["verify", "模块 4：视觉验证", "failed", `Backend stream unavailable in ${modeLabel}: ${error.message}`],
        ]
      : [
          ["render", "模块 1：渲染引擎", "done", "Fallback mode still provides a render placeholder."],
          ["locate", "模块 2：分层定位", "done", "Fallback mode provides a placeholder locate result."],
          ["fix", "模块 3：最小化修复", "done", "Fallback mode provides a demo patch result."],
          ["verify", "模块 4：视觉验证", "failed", `Backend stream unavailable in ${modeLabel}: ${error.message}`],
        ];

  details.forEach(([id, name, status, detail], index) => {
    onEvent?.({
      type: "step",
      payload: {
        id,
        name,
        status,
        detail,
        module_index: index + 1,
        module_total: 4,
        iteration: 1,
        max_iterations: 1,
      },
    });
  });
}
