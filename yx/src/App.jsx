import { useState } from "react";
import ChatPanel from "./components/ChatPanel";
import CodePanel from "./components/CodePanel";
import PreviewPanel from "./components/PreviewPanel";
import { demoCode, demoDiagnostics, demoPrompt, demoReport, initialMessages } from "./data/demo";
import { requestVisualDebugStream } from "./services/visualDebugService";

export default function App() {
  const [messages, setMessages] = useState(initialMessages);
  const [draft, setDraft] = useState(demoPrompt);
  const [code, setCode] = useState(demoCode);
  const [diagnostics, setDiagnostics] = useState(demoDiagnostics);
  const [report, setReport] = useState(demoReport);
  const [artifacts, setArtifacts] = useState({});
  const [uploadedImages, setUploadedImages] = useState([]);
  const [isRunning, setIsRunning] = useState(false);
  const [strategy, setStrategy] = useState("pipeline");

  const appendMessage = (role, content) => {
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role,
        content,
      },
    ]);
  };

  const handlePipelineEvent = (event) => {
    if (event.type === "session" && event.payload?.message) {
      appendMessage("assistant", event.payload.message);
      return;
    }

    if (event.type !== "step" || !event.payload) {
      return;
    }

    const { module_index, module_total, name, status, detail, iteration, max_iterations } = event.payload;
    const statusLabel =
      status === "done" ? "完成" : status === "failed" ? "失败" : status === "active" ? "进行中" : "等待中";
    appendMessage(
      "assistant",
      `${name}（${module_index}/${module_total}）${statusLabel}。第 ${iteration}/${max_iterations} 轮：${detail}`
    );
  };

  const runDebug = async (prompt) => {
    setIsRunning(true);

    try {
      const result = await requestVisualDebugStream({
        prompt,
        code,
        screenshots: uploadedImages.map((item) => item.dataUrl),
        strategy,
        onEvent: handlePipelineEvent,
      });

      setDiagnostics(result.diagnostics);
      setReport(result.report);
      setArtifacts(result.artifacts || {});

      appendMessage(
        "assistant",
        `诊断已结束。当前模式：${result.report.strategy}；验证结果：${result.report.validation}；问题类型：${result.report.errorType}。`
      );
    } finally {
      setIsRunning(false);
    }
  };

  const handleSubmitPrompt = async (event) => {
    event.preventDefault();
    const prompt = draft.trim();
    if (!prompt || isRunning) {
      return;
    }

    appendMessage("user", `[${strategy === "end_to_end" ? "方案 A" : "方案 B"}] ${prompt}`);
    await runDebug(prompt);
    setDraft("");
  };

  const handleCopyCode = async () => {
    await navigator.clipboard.writeText(code);
  };

  const handleUploadImage = (files) => {
    if (!files || files.length === 0) {
      return;
    }

    Array.from(files).forEach((file) => {
      const reader = new FileReader();
      reader.onload = () => {
        setUploadedImages((current) => [
          ...current,
          {
            id: crypto.randomUUID(),
            name: file.name,
            dataUrl: String(reader.result),
          },
        ]);
        appendMessage("assistant", `已附加图片：${file.name}。它会作为参考截图参与 ${strategy === "end_to_end" ? "方案 A" : "方案 B"}。`);
      };
      reader.readAsDataURL(file);
    });
  };

  const handleRemoveImage = (attachmentId) => {
    const target = uploadedImages.find((item) => item.id === attachmentId);
    setUploadedImages((current) => current.filter((item) => item.id !== attachmentId));
    if (target) {
      appendMessage("assistant", `已移除附加图片：${target.name}。`);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Multimodal Debug Workspace</p>
          <h1>VisualFix</h1>
        </div>
        <div className="status-group">
          <span className="status-pill status-online">Locate VLM Ready</span>
          <span className="status-pill status-online">Repair VLM Ready</span>
          <span className="status-pill">{strategy === "end_to_end" ? "Mode: A" : "Mode: B"}</span>
        </div>
      </header>

      <main className="workspace-grid">
        <ChatPanel
          attachments={uploadedImages}
          draft={draft}
          isRunning={isRunning}
          messages={messages}
          onChangeDraft={setDraft}
          onRemoveImage={handleRemoveImage}
          onStrategyChange={setStrategy}
          onUploadImage={handleUploadImage}
          onSubmit={handleSubmitPrompt}
          strategy={strategy}
        />
        <CodePanel code={code} onChangeCode={setCode} onCopyCode={handleCopyCode} />
        <PreviewPanel
          code={code}
          diagnostics={diagnostics}
          previewImage={artifacts.repaired_screenshot || artifacts.initial_screenshot || null}
          report={report}
        />
      </main>
    </div>
  );
}
