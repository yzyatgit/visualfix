export default function CodePanel({ code, onChangeCode, onCopyCode }) {
  return (
    <section className="panel code-panel">
      <div className="panel-header">
        <div>
          <p className="panel-tag">Generated Code</p>
          <h2>界面代码</h2>
        </div>
        <div className="inline-actions">
          <button className="ghost-btn" onClick={onCopyCode} type="button">
            复制代码
          </button>
        </div>
      </div>

      <div className="editor-toolbar">
        <span className="status-pill">HTML / CSS Playground</span>
        <span className="status-pill">Auto Preview</span>
      </div>

      <label className="sr-only" htmlFor="code-editor">
        代码编辑器
      </label>
      <textarea
        className="code-editor"
        id="code-editor"
        onChange={(event) => onChangeCode(event.target.value)}
        spellCheck="false"
        value={code}
      />
    </section>
  );
}
