import { useEffect, useState } from "react";

import { useCountUp } from "../hooks";
import { mediaTypeOf, type MediaType, type PredictionResult } from "../services/api";

interface ResultPanelProps {
  file: File | null;
  loading: boolean;
  result: PredictionResult | null;
  error: string;
}

const STEPS: Record<MediaType, string[]> = {
  image: ["upload received", "resize → 224×224, normalise", "ResNet18 forward pass", "softmax → P(real), P(fake)"],
  video: ["upload received", "sampling 16 frames", "YuNet face detection + crop", "EfficientNet-B0 features ×16", "BiLSTM + attention over time", "softmax → P(real), P(fake)"],
  audio: ["upload received", "resample → 16 kHz mono, 4 s", "128-band Mel-spectrogram", "CNN + LSTM forward pass", "softmax → P(real), P(fake)"],
};

function AnalysisLog({ type }: { type: MediaType }) {
  const [shown, setShown] = useState(1);
  useEffect(() => {
    const timer = window.setInterval(() => setShown((n) => Math.min(n + 1, STEPS[type].length)), 550);
    return () => window.clearInterval(timer);
  }, [type]);
  return (
    <div className="terminal">
      <div className="terminal-bar"><i /><i /><i /><span>deepshield — analysis</span></div>
      <ol>
        {STEPS[type].slice(0, shown).map((step, i) => (
          <li key={step}>
            <span className="t-time">[{String(i * 0.55).padEnd(4, "0").slice(0, 4)}s]</span>
            <span className={i === shown - 1 ? "t-run" : "t-ok"}>{i === shown - 1 ? "▸" : "✓"}</span>
            {step}
          </li>
        ))}
      </ol>
    </div>
  );
}

function Gauge({ value, fake }: { value: number; fake: boolean }) {
  const shown = useCountUp(value * 100);
  const r = 70;
  const c = 2 * Math.PI * r;
  return (
    <div className={`gauge ${fake ? "is-fake" : "is-real"}`}>
      <svg viewBox="0 0 170 170" role="img" aria-label={`Confidence ${(value * 100).toFixed(1)}%`}>
        <circle className="gauge-track" cx="85" cy="85" r={r} />
        <circle className="gauge-value" cx="85" cy="85" r={r} strokeDasharray={c} strokeDashoffset={c * (1 - shown / 100)} />
      </svg>
      <div className="gauge-center">
        <strong>{shown.toFixed(1)}<small>%</small></strong>
        <span>confidence</span>
      </div>
    </div>
  );
}

function ResultPanel({ file, loading, result, error }: ResultPanelProps) {
  const type = file ? mediaTypeOf(file) : null;
  let body;

  if (loading && type) {
    body = <AnalysisLog type={type} />;
  } else if (error) {
    body = (
      <div className="notice notice-error">
        <strong>Analysis failed</strong>
        <p>{error}</p>
      </div>
    );
  } else if (result?.prediction === "unavailable") {
    body = (
      <div className="notice">
        <strong>Model not available</strong>
        <p>{result.message}</p>
      </div>
    );
  } else if (result) {
    const fake = result.prediction === "fake";
    const d = result.details ?? {};
    const real = result.real_probability ?? 0;
    body = (
      <div className={`verdict-wrap ${fake ? "v-fake" : "v-real"}`}>
        <div className="verdict">
          <Gauge value={result.confidence ?? 0} fake={fake} />
          <div className="verdict-copy">
            <span className="kicker">Verdict</span>
            <strong className="verdict-word">{fake ? "FAKE" : "REAL"}</strong>
            <p>
              {fake
                ? "Patterns consistent with AI generation or manipulation were detected."
                : "No manipulation patterns the model was trained on were detected."}
            </p>
          </div>
        </div>

        <div className="split">
          <div className="split-labels">
            <span className="t-real">Real {(real * 100).toFixed(1)}%</span>
            <span className="t-fake">Fake {((result.fake_probability ?? 0) * 100).toFixed(1)}%</span>
          </div>
          <div className="split-bar">
            <div className="split-real" style={{ width: `${real * 100}%` }} />
            <div className="split-fake" />
          </div>
        </div>

        {d.faces && d.faces.length > 0 && (
          <div className="faces">
            <span className="kicker">Face crops analysed · {d.frames_analyzed} frames</span>
            <div className="face-strip">
              {d.faces.map((src, i) => (
                <figure key={i} style={{ animationDelay: `${i * 70}ms` }}>
                  <img src={src} alt={`Face crop ${i + 1}`} />
                  <figcaption>F{String(i + 1).padStart(2, "0")}</figcaption>
                </figure>
              ))}
            </div>
          </div>
        )}

        <dl className="facts">
          <div><dt>Model</dt><dd>{result.model}</dd></div>
          {d.width !== undefined && <div><dt>Resolution</dt><dd>{d.width}×{d.height}</dd></div>}
          {d.duration_seconds !== undefined && <div><dt>Audio</dt><dd>{d.duration_seconds}s · {d.analyzed_seconds}s analysed</dd></div>}
          <div><dt>Latency</dt><dd>{((result.processing_ms ?? 0) / 1000).toFixed(2)} s</dd></div>
        </dl>
      </div>
    );
  } else {
    body = (
      <div className="idle">
        <div className="radar"><span /><span /><span /></div>
        <p>{file ? "Ready. Run the analysis to see the verdict." : "Awaiting input"}</p>
        <span className="muted">Results, confidence and the evidence the model used appear here.</span>
      </div>
    );
  }

  return (
    <section className="panel glass" aria-live="polite">
      <div className="panel-head">
        <span className="panel-index">02</span>
        <h2>Verdict</h2>
      </div>
      <div className="panel-body">{body}</div>
    </section>
  );
}

export default ResultPanel;
