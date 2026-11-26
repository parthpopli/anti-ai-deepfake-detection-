import type { PredictionResult } from "../services/api";

export type HistoryItem = PredictionResult & { at: Date };

function History({ items }: { items: HistoryItem[] }) {
  return (
    <section className="section">
      <div className="section-head">
        <span className="kicker">This session</span>
        <h2>Recent analyses</h2>
      </div>
      <ul className="history glass">
        {items.map((item, i) => (
          <li key={i}>
            <span className={`type-tag tag-${item.file_type}`}>{item.file_type}</span>
            <span className="file-name" title={item.filename}>{item.filename}</span>
            <span className={`pill ${item.prediction === "fake" ? "pill-fake" : "pill-real"}`}>
              {item.prediction} · {((item.confidence ?? 0) * 100).toFixed(0)}%
            </span>
            <time className="mono muted">{item.at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}</time>
          </li>
        ))}
      </ul>
    </section>
  );
}

export default History;
