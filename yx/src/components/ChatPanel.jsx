export default function ChatPanel({
  attachments,
  draft,
  isRunning,
  messages,
  onChangeDraft,
  onRemoveImage,
  onStrategyChange,
  onUploadImage,
  onSubmit,
  strategy,
}) {
  return (
    <section className="panel chat-panel">
      <div className="panel-header">
        <div>
          <p className="panel-tag">Assistant</p>
          <h2>需求与调试对话</h2>
        </div>
      </div>

      <div className="chat-feed">
        {messages.map((message) => (
          <article className={`message ${message.role}`} key={message.id}>
            <p className="message-role">{message.role === "assistant" ? "VisualFix 助手" : "你"}</p>
            <p>{message.content}</p>
          </article>
        ))}
      </div>

      <form className="chat-compose" onSubmit={onSubmit}>
        <div className="editor-toolbar">
          <button
            className={strategy === "end_to_end" ? "primary-btn" : "ghost-btn"}
            onClick={() => onStrategyChange("end_to_end")}
            type="button"
          >
            方案 A
          </button>
          <button
            className={strategy === "pipeline" ? "primary-btn" : "ghost-btn"}
            onClick={() => onStrategyChange("pipeline")}
            type="button"
          >
            方案 B
          </button>
        </div>

        {attachments.length > 0 ? (
          <div className="attachment-bar">
            {attachments.map((attachment) => (
              <div className="attachment-chip" key={attachment.id}>
                <svg aria-hidden="true" className="attachment-icon" viewBox="0 0 24 24">
                  <path
                    d="M7.5 7.5h9a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2Z"
                    fill="none"
                    stroke="currentColor"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth="1.8"
                  />
                  <path
                    d="m8.5 14.5 2.4-2.5 2.3 2 2.3-3 1.5 3.5"
                    fill="none"
                    stroke="currentColor"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth="1.8"
                  />
                  <circle cx="10" cy="10" fill="currentColor" r="1.1" />
                </svg>
                <span className="attachment-name" title={attachment.name}>
                  {attachment.name}
                </span>
                <button
                  aria-label={`删除图片附件 ${attachment.name}`}
                  className="attachment-remove"
                  onClick={() => onRemoveImage(attachment.id)}
                  title="删除图片"
                  type="button"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        ) : null}

        <label className="input-label" htmlFor="chat-input">
          输入需求、复现现象或修复目标
        </label>
        <textarea
          id="chat-input"
          onChange={(event) => onChangeDraft(event.target.value)}
          placeholder="例如：请对照参考截图检查按钮是否错位、文字是否溢出，并只修改必要的 CSS 行。"
          rows={5}
          value={draft}
        />

        <div className="compose-actions">
          <span className="helper-text">
            当前模式：{strategy === "end_to_end" ? "方案 A（端到端修复）" : "方案 B（分层定位 + 最小化修复）"}
          </span>
          <div className="compose-buttons">
            <label aria-label="插入图片" className="upload-btn upload-icon-btn" htmlFor="chat-image-upload" title="插入图片">
              <svg aria-hidden="true" className="upload-icon" viewBox="0 0 24 24">
                <path
                  d="M7.5 7.5h9a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2Z"
                  fill="none"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="1.8"
                />
                <path
                  d="m8.5 14.5 2.4-2.5 2.3 2 2.3-3 1.5 3.5"
                  fill="none"
                  stroke="currentColor"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth="1.8"
                />
                <circle cx="10" cy="10" fill="currentColor" r="1.1" />
              </svg>
            </label>
            <input
              accept="image/*"
              hidden
              id="chat-image-upload"
              multiple
              onChange={(event) => {
                onUploadImage(event.target.files);
                event.target.value = "";
              }}
              type="file"
            />
            <button className="primary-btn" disabled={isRunning} type="submit">
              {isRunning ? "诊断中..." : "诊断"}
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
