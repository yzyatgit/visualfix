export default function PreviewPanel({ code, diagnostics, previewImage, report }) {
  const previewSrc = previewImage ? `data:image/png;base64,${previewImage}` : null;

  return (
    <section className="panel preview-panel">
      <div className="panel-header">
        <div>
          <p className="panel-tag">Rendered Screenshot + Report</p>
          <h2>渲染预览与修复结果</h2>
        </div>
      </div>

      <div className="preview-stage">
        {previewSrc ? (
          <img alt="VisualFix rendered preview" className="preview-image" src={previewSrc} />
        ) : (
          <iframe id="preview-frame" srcDoc={code} title="实时预览" />
        )}
      </div>

      <div className="vision-diagnostics">
        <div className="result-section">
          <div className="vision-headline">
            <span className="status-dot"></span>
            <h3>视觉 Agent 诊断</h3>
          </div>
          <p className="vision-caption">
            右侧优先展示服务端渲染截图；若后端尚未返回截图，会暂时回退为浏览器内实时预览。
          </p>
          <div className="vision-results">
            {diagnostics.map((item) => (
              <article className="diagnostic-card" key={item.title}>
                <div className="diagnostic-topline">
                  <span className="diagnostic-badge"></span>
                  <strong className="diagnostic-title">{item.title}</strong>
                </div>
                <p className="diagnostic-body">{item.body}</p>
              </article>
            ))}
          </div>
        </div>

        <div className="result-section">
          <div className="vision-headline">
            <span className="status-dot"></span>
            <h3>结构化修复报告</h3>
          </div>
          <div className="report-grid">
            <div className="report-item">
              <span className="report-label">Strategy</span>
              <span className="report-value">{report.strategy}</span>
            </div>
            <div className="report-item">
              <span className="report-label">Scenario</span>
              <span className="report-value">{report.scenario}</span>
            </div>
            <div className="report-item">
              <span className="report-label">Viewport</span>
              <span className="report-value">{report.viewport}</span>
            </div>
            <div className="report-item">
              <span className="report-label">Error Type</span>
              <span className="report-value">{report.errorType}</span>
            </div>
            <div className="report-item">
              <span className="report-label">BBox</span>
              <span className="report-value">{report.bbox}</span>
            </div>
            <div className="report-item">
              <span className="report-label">Validation</span>
              <span className="report-value">{report.validation}</span>
            </div>
            <div className="report-item report-span">
              <span className="report-label">DOM Path</span>
              <span className="report-value report-code">{report.domPath}</span>
            </div>
            <div className="report-item">
              <span className="report-label">CSS Lines</span>
              <span className="report-value">{report.cssLines}</span>
            </div>
            <div className="report-item">
              <span className="report-label">Iterations</span>
              <span className="report-value">{report.iterationCount}</span>
            </div>
            <div className="report-item report-span">
              <span className="report-label">Root Cause</span>
              <span className="report-value">{report.rootCause}</span>
            </div>
            <div className="report-item report-span">
              <span className="report-label">Minimal Diff</span>
              <pre className="report-diff">{report.patch}</pre>
            </div>
            <div className="report-item report-span">
              <span className="report-label">Summary</span>
              <span className="report-value">{report.summary}</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
