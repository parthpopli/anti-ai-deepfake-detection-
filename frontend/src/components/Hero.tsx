import type { Health, MediaType } from "../services/api";

const ORDER: MediaType[] = ["image", "video", "audio"];

function Hero({ health }: { health: Health | null }) {
  return (
    <section className="hero" id="top">
      <div className="hero-copy">
        <span className="chip">
          <span className="chip-dot" /> Multimodal deepfake forensics
        </span>
        <h1>
          Spot the <span className="gradient-text">synthetic</span>
          <br />
          before it spreads.
        </h1>
        <p className="lede">
          DeepShield inspects images, video and voice with three dedicated neural networks,
          then shows you exactly what it looked at and how sure it is.
        </p>
        <div className="hero-actions">
          <a className="button button-primary" href="#analyze">Analyze a file</a>
          <a className="button button-ghost" href="#pipeline">How it works</a>
        </div>
      </div>

      <div className="hero-stats">
        {ORDER.map((type) => {
          const info = health?.models[type];
          const acc = info?.accuracy;
          return (
            <div className="stat glass" key={type}>
              <span className={`type-tag tag-${type}`}>{type}</span>
              <strong>{acc != null ? `${(acc * 100).toFixed(1)}%` : "—"}</strong>
              <span className="stat-label">{info?.name ?? "loading model…"}</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default Hero;
