import { useEffect, useState } from "react";

/** Animate a number from 0 to `target` (ease-out). */
export function useCountUp(target: number, duration = 900) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      setValue(target * (1 - Math.pow(1 - t, 3)));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, duration]);
  return value;
}

/** Decode an audio file in the browser and return `bars` normalised peak values (0..1). */
export function useWaveform(file: File | null, bars = 96) {
  const [peaks, setPeaks] = useState<number[] | null>(null);
  useEffect(() => {
    setPeaks(null);
    if (!file || !file.type.startsWith("audio/")) return;
    let cancelled = false;
    const context = new AudioContext();
    file
      .arrayBuffer()
      .then((buffer) => context.decodeAudioData(buffer))
      .then((audio) => {
        const data = audio.getChannelData(0);
        const step = Math.max(1, Math.floor(data.length / bars));
        const values = Array.from({ length: bars }, (_, i) => {
          let peak = 0;
          for (let j = i * step; j < Math.min(data.length, (i + 1) * step); j++) peak = Math.max(peak, Math.abs(data[j]));
          return peak;
        });
        const max = Math.max(...values, 1e-6);
        if (!cancelled) setPeaks(values.map((v) => v / max));
      })
      .catch(() => undefined)
      .finally(() => context.close());
    return () => {
      cancelled = true;
    };
  }, [file, bars]);
  return peaks;
}
