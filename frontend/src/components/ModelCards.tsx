import type { Health, MediaType } from "../services/api";

const DETAILS: Record<MediaType, { text: string; spec: string[] }> = {
  image: {
    text: "A fine-tuned ResNet18 that picks up texture and frequency artefacts left behind by image generators.",
    spec: ["224×224 RGB", "ResNet18", "11.2 M params"],
  },
  video: {
    text: "Crops the face in 16 frames, embeds each with EfficientNet-B0, and a BiLSTM with attention checks consistency over time.",
    spec: ["16 face crops", "EfficientNet-B0", "BiLSTM + attention"],
  },
  audio: {
    text: "Turns 4 s of speech into a Mel-spectrogram; a CNN reads the spectrum and an LSTM models how it evolves.",
    spec: ["16 kHz · 4 s", "128 Mel bands", "CNN + LSTM"],
  },
};

function Ring({ value }: { value: number | null }) {
  const r = 26;
  const c = 2 * Math.PI * r;
  return (
    <svg className="ring" viewBox="0 0 64 64" aria-hidden="true">
      <circle cx="32" cy="32" r={r} className="ring-track" />
      <circle cx="32" cy="32" r={r} className="ring-value" strokeDasharray={c} strokeDashoffset={c * (1 - (value ?? 0))} />
    </svg>
  );
}

function ModelCards({ health, online }: { health: Health | null; online: boolean | null }) {
  return (
    <section className="section" id="models">
      <div className="section-head">
        <span className="kicker">Under the hood</span>
        <h2>Three specialist models</h2>
      </div>
      <div className="model-grid">
        {(["image", "video", "audio"] as MediaType[]).map((type) => {
          const info = health?.models[type];
          return (
            <article className={`model glass model-${type}`} key={type}>
              <div className="model-top">
                <span className={`type-tag tag-${type}`}>{type}</span>
                <span className={`pill ${info?.available ? "pill-on" : "pill-off"}`}>
                  {online === false ? "offline" : info ? (info.available ? "loaded" : "not trained") : "…"}
                </span>
              </div>
              <h3>{info?.name ?? "—"}</h3>
              <p>{DETAILS[type].text}</p>
              <ul className="spec">{DETAILS[type].spec.map((s) => <li key={s}>{s}</li>)}</ul>
              <div className="model-metric">
                <Ring value={info?.accuracy ?? null} />
                <div>
                  <strong>{info?.accuracy != null ? `${(info.accuracy * 100).toFixed(1)}%` : "—"}</strong>
                  <span>
                    accuracy{info?.metric_split ? ` · ${info.metric_split} set` : ""}
                    {info?.auc != null ? ` · AUC ${info.auc.toFixed(2)}` : ""}
                  </span>
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

export default ModelCards;
