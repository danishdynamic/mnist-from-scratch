import { useEffect, useRef, useState } from "react";

const SIZE = 280;

function paintWhite(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, SIZE, SIZE);
  return ctx;
}

// Crop to the digit and centre it, MNIST style (20px digit in a 28px box).
function centreDigit(canvas) {
  const { data } = canvas.getContext("2d").getImageData(0, 0, SIZE, SIZE);
  let left = SIZE, top = SIZE, right = -1, bottom = -1;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (data[(y * SIZE + x) * 4] < 128) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
      }
    }
  }
  if (right < 0) return null; // nothing drawn
  const w = right - left + 1;
  const h = bottom - top + 1;
  const scale = 200 / Math.max(w, h);
  const out = document.createElement("canvas");
  out.width = out.height = SIZE;
  paintWhite(out).drawImage(
    canvas, left, top, w, h,
    (SIZE - w * scale) / 2, (SIZE - h * scale) / 2, w * scale, h * scale
  );
  return out;
}

export default function App() {
  const canvasRef = useRef(null);
  const drawing = useRef(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => { paintWhite(canvasRef.current); }, []);

  const point = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    return [
      ((e.clientX - rect.left) * SIZE) / rect.width,
      ((e.clientY - rect.top) * SIZE) / rect.height,
    ];
  };

  const start = (e) => {
    drawing.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const ctx = canvasRef.current.getContext("2d");
    ctx.lineWidth = 22;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.strokeStyle = "black";
    ctx.beginPath();
    ctx.moveTo(...point(e));
  };

  const move = (e) => {
    if (!drawing.current) return;
    const ctx = canvasRef.current.getContext("2d");
    ctx.lineTo(...point(e));
    ctx.stroke();
  };

  const stop = () => { drawing.current = false; };

  const clear = () => {
    paintWhite(canvasRef.current);
    setResult(null);
    setError("");
  };

  const predict = () => {
    const image = centreDigit(canvasRef.current);
    if (!image) return setError("Draw a digit first.");
    setError("");
    setLoading(true);
    image.toBlob(async (blob) => {
      try {
        const body = new FormData();
        body.append("file", blob, "digit.png");
        const res = await fetch("/predict", { method: "POST", body });
        if (!res.ok) throw new Error(`API error ${res.status}`);
        setResult(await res.json());
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    });
  };

  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-4 bg-slate-900 p-4 text-white">
      <h1 className="text-2xl font-bold">Digit recogniser</h1>
      <canvas
        ref={canvasRef}
        width={SIZE}
        height={SIZE}
        onPointerDown={start}
        onPointerMove={move}
        onPointerUp={stop}
        onPointerCancel={stop}
        className="w-72 touch-none cursor-crosshair rounded-xl"
      />
      <div className="flex gap-3">
        <button onClick={predict} disabled={loading} className="rounded-lg bg-indigo-500 px-5 py-2 font-medium hover:bg-indigo-400 disabled:opacity-50">
          {loading ? "Predicting…" : "Predict"}
        </button>
        <button onClick={clear} className="rounded-lg bg-slate-700 px-5 py-2 hover:bg-slate-600">
          Clear
        </button>
      </div>
      {error && <p className="text-red-400">{error}</p>}
      {result && (
        <p className="text-lg">
          <span className="text-5xl font-bold">{result.digit}</span>{" "}
          {(result.confidence * 100).toFixed(1)}% confident
        </p>
      )}
    </main>
  );
}
