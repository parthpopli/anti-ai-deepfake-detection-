import { useRef, useState, type DragEvent } from "react";

import { useWaveform } from "../hooks";
import { mediaTypeOf, type Sample } from "../services/api";

interface UploadPanelProps {
  file: File | null;
  previewUrl: string | null;
  loading: boolean;
  samples: Sample[];
  extensions?: string[];
  onSelect: (file: File) => void;
  onSample: (sample: Sample) => void;
  onClear: () => void;
  onAnalyze: () => void;
}

function formatSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function Waveform({ peaks, active }: { peaks: number[]; active: boolean }) {
  return (
    <div className={`waveform ${active ? "waveform-active" : ""}`} aria-hidden="true">
      {peaks.map((p, i) => (
        <span key={i} style={{ height: `${Math.max(6, p * 100)}%`, animationDelay: `${(i % 12) * 60}ms` }} />
      ))}
    </div>
  );
}

function UploadPanel(props: UploadPanelProps) {
  const { file, previewUrl, loading, samples, extensions, onSelect, onSample, onClear, onAnalyze } = props;
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [warning, setWarning] = useState("");
  const [videoFailed, setVideoFailed] = useState(false);
  const [tinyImage, setTinyImage] = useState<string | null>(null);
  const type = file ? mediaTypeOf(file) : null;
  const peaks = useWaveform(type === "audio" ? file : null);

  function accept(candidate: File | undefined) {
    if (!candidate) return;
    if (!mediaTypeOf(candidate)) {
      setWarning("That file type isn't supported. Use an image, video or audio file.");
      return;
    }
    setWarning("");
    setVideoFailed(false);
    setTinyImage(null);
    onSelect(candidate);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    accept(event.dataTransfer.files?.[0]);
  }

  return (
    <section className="panel glass">
      <div className="panel-head">
        <span className="panel-index">01</span>
        <h2>Input</h2>
        {file && !loading && <button className="link-button" onClick={onClear}>Clear</button>}
      </div>

      <div
        className={`viewfinder ${dragging ? "is-dragging" : ""} ${loading ? "is-scanning" : ""} ${file ? "has-file" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <i className="corner tl" /><i className="corner tr" /><i className="corner bl" /><i className="corner br" />
        {loading && <div className="scanline" />}

        {!file && (
          <button className="drop-cta" onClick={() => input.current?.click()}>
            <span className="drop-orb">
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
              </svg>
            </span>
            <strong>Drop media to inspect</strong>
            <span>or click to browse your files</span>
            {extensions && <code>{extensions.join(" ")}</code>}
          </button>
        )}

        {file && type === "image" && previewUrl && (
          <>
            <img
              className={`media ${tinyImage ? "pixelated" : ""}`}
              src={previewUrl}
              alt="Selected upload"
              onLoad={(e) => {
                const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
                setTinyImage(Math.max(w, h) < 160 ? `${w}×${h} px` : null);
              }}
            />
            {tinyImage && <span className="media-badge">{tinyImage} · shown enlarged</span>}
          </>
        )}
        {file && type === "video" && previewUrl && !videoFailed && (
          <video
            key={previewUrl}
            className="media"
            src={previewUrl}
            controls={!loading}
            muted
            autoPlay
            loop
            playsInline
            onError={() => setVideoFailed(true)}
          />
        )}
        {file && type === "video" && videoFailed && (
          <div className="no-preview">
            <strong>Preview not supported by this browser</strong>
            <span>This video's codec can't be played here, but the backend can still analyse it.</span>
          </div>
        )}
        {file && type === "audio" && previewUrl && (
          <div className="audio-stage">
            {peaks ? <Waveform peaks={peaks} active={loading} /> : <div className="waveform-loading">decoding audio…</div>}
            <audio src={previewUrl} controls />
          </div>
        )}
      </div>

      {file && (
        <div className="file-row">
          <span className={`type-tag tag-${type}`}>{type}</span>
          <span className="file-name" title={file.name}>{file.name}</span>
          <span className="mono muted">{formatSize(file.size)}</span>
        </div>
      )}

      <input
        ref={input}
        type="file"
        hidden
        accept="image/*,video/*,audio/*"
        onChange={(e) => {
          accept(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      {warning && <p className="inline-warning">{warning}</p>}

      <button className="analyze" onClick={onAnalyze} disabled={!file || loading}>
        <span>{loading ? "Scanning…" : "Run forensic analysis"}</span>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6" /></svg>
      </button>

      {samples.length > 0 && (
        <div className="samples">
          <span className="samples-label">No file handy? Try a sample</span>
          <div className="sample-list">
            {samples.map((s) => (
              <button key={s.name} className="sample" disabled={loading} onClick={() => onSample(s)}>
                <span className={`dot dot-${s.type}`} />
                {s.type} · <em className={s.label === "fake" ? "t-fake" : "t-real"}>{s.label}</em>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

export default UploadPanel;
