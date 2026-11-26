import { useEffect, useState } from "react";

import Header from "./components/Header";
import Hero from "./components/Hero";
import History, { type HistoryItem } from "./components/History";
import HowItWorks from "./components/HowItWorks";
import ModelCards from "./components/ModelCards";
import ResultPanel from "./components/ResultPanel";
import UploadPanel from "./components/UploadPanel";
import { getHealth, getSamples, loadSample, predictFile, type Health, type PredictionResult, type Sample } from "./services/api";

import "./App.css";

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      getHealth()
        .then((h) => {
          if (cancelled) return;
          setHealth(h);
          setOnline(true);
        })
        .catch(() => !cancelled && setOnline(false));
    check();
    getSamples().then((s) => !cancelled && setSamples(s)).catch(() => undefined);
    const timer = window.setInterval(check, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  function selectFile(next: File) {
    setFile(next);
    setPreviewUrl(URL.createObjectURL(next));
    setResult(null);
    setError("");
  }

  function clearFile() {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
  }

  async function analyze(target: File | null = file) {
    if (!target) return;
    setLoading(true);
    setError("");
    setResult(null);
    const started = Date.now();
    try {
      const prediction = await predictFile(target);
      // keep the scan visible long enough to read the pipeline log
      await new Promise((r) => setTimeout(r, Math.max(0, 1800 - (Date.now() - started))));
      setResult(prediction);
      if (prediction.prediction !== "unavailable") {
        setHistory((items) => [{ ...prediction, at: new Date() }, ...items].slice(0, 8));
      }
    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Can't reach the backend. Start it with: uvicorn main:app"
          : err instanceof Error ? err.message : "Something went wrong",
      );
    } finally {
      setLoading(false);
    }
  }

  async function trySample(sample: Sample) {
    try {
      const sampleFile = await loadSample(sample);
      selectFile(sampleFile);
      analyze(sampleFile);
    } catch {
      setError("Could not load that sample from the backend.");
    }
  }

  return (
    <div className="app">
      <div className="backdrop" aria-hidden="true">
        <div className="orb orb-a" />
        <div className="orb orb-b" />
        <div className="orb orb-c" />
        <div className="grid" />
      </div>

      <Header online={online} />

      <main className="container">
        <Hero health={health} />

        <section className="workspace" id="analyze">
          <UploadPanel
            file={file}
            previewUrl={previewUrl}
            loading={loading}
            samples={samples}
            extensions={health?.extensions}
            onSelect={selectFile}
            onSample={trySample}
            onClear={clearFile}
            onAnalyze={() => analyze()}
          />
          <ResultPanel file={file} loading={loading} result={result} error={error} />
        </section>

        {history.length > 0 && <History items={history} />}
        <ModelCards health={health} online={online} />
        <HowItWorks />
      </main>

      <footer className="footer container">
        <span>DeepShield · Multimodal Deepfake Detection</span>
        <span className="mono">React · FastAPI · PyTorch · OpenCV · Librosa</span>
      </footer>
    </div>
  );
}

export default App;
