const STEPS = [
  { title: "Ingest", text: "The file goes to the FastAPI backend over your local network and is deleted as soon as it has been analysed." },
  { title: "Preprocess", text: "Images are resized, videos become 16 face crops, and audio becomes a 4-second Mel-spectrogram." },
  { title: "Infer", text: "The PyTorch model for that media type scores the input and outputs P(real) and P(fake)." },
  { title: "Explain", text: "You get the verdict and confidence, plus the evidence: the exact face crops or the waveform." },
];

function HowItWorks() {
  return (
    <section className="section" id="pipeline">
      <div className="section-head">
        <span className="kicker">Pipeline</span>
        <h2>From upload to verdict in seconds</h2>
      </div>
      <ol className="pipeline">
        {STEPS.map((step, i) => (
          <li className="glass" key={step.title}>
            <span className="step-number">{String(i + 1).padStart(2, "0")}</span>
            <h3>{step.title}</h3>
            <p>{step.text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default HowItWorks;
