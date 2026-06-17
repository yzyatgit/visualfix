export const demoPrompt =
  "请对照参考截图检查这个前端界面的按钮对齐、留白和文字溢出问题，并尽量只修改必要的 CSS 行。";

export const demoCode = `<!DOCTYPE html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <style>
      body {
        margin: 0;
        font-family: "Segoe UI", sans-serif;
        background: linear-gradient(135deg, #fff6eb 0%, #ffe1cf 100%);
        color: #28170f;
      }

      .canvas {
        min-height: 100vh;
        display: grid;
        place-items: center;
        padding: 32px;
      }

      .card {
        width: min(560px, 100%);
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid rgba(40, 23, 15, 0.1);
        border-radius: 28px;
        padding: 32px;
        box-shadow: 0 18px 60px rgba(124, 71, 35, 0.16);
      }

      .eyebrow {
        margin: 0 0 12px;
        font-size: 12px;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #9c5b34;
      }

      h1 {
        margin: 0;
        font-size: 42px;
        line-height: 0.95;
      }

      p {
        margin: 18px 0 0;
        line-height: 1.7;
        color: #6e4d38;
      }

      .actions {
        display: flex;
        gap: 12px;
        margin-top: 28px;
      }

      button {
        border: 0;
        border-radius: 999px;
        padding: 14px 18px;
        font: inherit;
        cursor: pointer;
      }

      .primary {
        color: #fff;
        background: linear-gradient(135deg, #df5c31 0%, #f49d5f 100%);
      }

      .secondary {
        background: #f6ece2;
        color: #28170f;
      }
    </style>
  </head>
  <body>
    <main class="canvas">
      <section class="card">
        <p class="eyebrow">VisualFix</p>
        <h1>让视觉问题也能被 Debug 看见</h1>
        <p>代码层和截图层同时诊断，可以更快发现布局错位、按钮层级、留白异常和文字溢出等问题。</p>
        <div class="actions">
          <button class="primary">开始诊断</button>
          <button class="secondary">查看截图</button>
        </div>
      </section>
    </main>
  </body>
</html>`;

export const demoDiagnostics = [
  {
    title: "Layout check",
    body: "The report area is ready to show visual diagnostics, DOM path, CSS line numbers, and minimal diff results.",
  },
  {
    title: "Visual risk",
    body: "If the content grows further, keep an eye on button wrapping, long headings, and compressed whitespace on mobile.",
  },
];

export const demoReport = {
  strategy: "方案 B：Pipeline",
  scenario: "Reference screenshot driven",
  viewport: "1280 × 720",
  errorType: "layout",
  bbox: "[327.00, 261.77, 953.00, 522.23]",
  domPath: "body > main:nth-of-type(1) > section:nth-of-type(1) > div:nth-of-type(1) > button:nth-of-type(1)",
  cssLines: "14-14",
  rootCause: "The button padding pushes the visual center off balance, so a minimal property tweak is enough.",
  iterationCount: 1,
  validation: "fixed=true",
  patch: `- padding: 14px 18px;
+ padding: 12px 16px;`,
  summary: "The frontend is ready to present both pipeline results and end-to-end repair results from the backend.",
};

export const initialMessages = [
  {
    id: "assistant-intro",
    role: "assistant",
    content:
      "把需求、异常现象和参考截图发给我，然后选择方案 A 或方案 B 再点击“诊断”。系统会把每一步执行结果写回聊天区。",
  },
];
