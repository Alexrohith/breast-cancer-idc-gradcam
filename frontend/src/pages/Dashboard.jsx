import { useEffect, useState } from "react";
import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard" },
  { id: "history", label: "History" },
  { id: "about", label: "About" },
];

const RISK_STYLES = {
  High: "bg-red-500/20 text-red-300 border border-red-500/40",
  Moderate: "bg-amber-500/20 text-amber-300 border border-amber-500/40",
  Low: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40",
};

function getConfidenceLevel(confidence) {
  if (confidence >= 0.85) return "High";
  if (confidence >= 0.65) return "Moderate";
  return "Low";
}

export default function Dashboard() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [preview, setPreview] = useState(null);
  const [fileName, setFileName] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");

  const [view, setView] = useState("overlay");
  const [opacity, setOpacity] = useState(0.55);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    let active = true;
    axios
      .get(`${API_BASE_URL}/health`, { timeout: 4000 })
      .then((res) => {
        if (!active) return;
        setApiStatus(res.data?.model_loaded ? "online" : "degraded");
      })
      .catch(() => {
        if (active) setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file (PNG, JPG, or JPEG).");
      return;
    }

    const localPreview = URL.createObjectURL(file);
    setPreview(localPreview);
    setFileName(file.name);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      const data = res.data;
      setResult(data);
      setApiStatus("online");

      setHistory((prev) => [
        {
          id: Date.now(),
          fileName: file.name,
          preview: localPreview,
          prediction: data.prediction,
          confidence: data.confidence,
          probability: data.probability,
          riskLevel: data.risk_level,
          inferenceMs: data.inference_time_ms,
          time: new Date().toLocaleString(),
        },
        ...prev,
      ]);
    } catch (err) {
      const detail =
        err?.response?.data?.detail ||
        "Could not reach the backend API. Make sure FastAPI is running on the configured URL.";
      setError(detail);
      if (!err?.response) setApiStatus("offline");
    } finally {
      setLoading(false);
    }
  };

  const heatmapSrc = result?.heatmap
    ? `data:image/png;base64,${result.heatmap}`
    : null;

  const isPositive = result?.prediction === "Positive";
  const confidence = result?.confidence ?? 0;
  const probability = result?.probability ?? 0;
  const threshold = result?.threshold ?? 0.5;
  const riskLevel = result?.risk_level ?? "Low";
  const confidenceLevel = getConfidenceLevel(confidence);

  const statusBadge = {
    online: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    degraded: "bg-amber-500/20 text-amber-300 border-amber-500/40",
    offline: "bg-red-500/20 text-red-300 border-red-500/40",
    checking: "bg-slate-700/60 text-slate-300 border-slate-600",
  }[apiStatus];

  const handleExportHeatmap = () => {
    if (!heatmapSrc) return;
    const link = document.createElement("a");
    link.href = heatmapSrc;
    link.download = `gradcam-${fileName || "scan"}.png`;
    link.click();
  };

  return (
    <div className="flex bg-[#020617] text-slate-100 min-h-screen">
      {/* Sidebar */}
      <aside className="w-64 bg-[#0b1220] border-r border-slate-800 p-6 flex flex-col justify-between shrink-0">
        <div>
          <h1 className="text-cyan-400 text-xl font-bold tracking-tight">
            Sentinel Eye AI
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            IDC Histopathology Classifier
          </p>

          <nav className="mt-8 space-y-1.5">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full text-left px-3 py-2 rounded-lg text-sm transition ${
                  activeTab === item.id
                    ? "bg-cyan-500/15 text-cyan-300 font-medium border border-cyan-500/30"
                    : "text-slate-400 hover:text-white hover:bg-slate-800/60 border border-transparent"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>

        <div className="space-y-3">
          <div className={`text-xs px-3 py-2 rounded-lg border ${statusBadge}`}>
            API Status:{" "}
            <span className="font-semibold capitalize">{apiStatus}</span>
          </div>
          <p className="text-[11px] text-slate-500 leading-relaxed">
            For research and educational use only. Not a clinical diagnostic
            device.
          </p>
        </div>
      </aside>

      {/* Main content */}
      <main className="flex-1 p-8 space-y-6 overflow-x-hidden">
        {activeTab === "dashboard" && (
          <>
            <header className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold">Analysis Dashboard</h2>
                <p className="text-sm text-slate-400">
                  Upload a breast histopathology patch to run ResNet-18
                  classification and Grad-CAM visualization.
                </p>
              </div>
              <label className="cursor-pointer bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm px-4 py-2 rounded-lg transition">
                Upload Patch
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleUpload}
                  className="hidden"
                />
              </label>
            </header>

            {error && (
              <div className="bg-red-500/15 border border-red-500/40 text-red-200 text-sm px-4 py-3 rounded-lg">
                {error}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Image Viewer */}
              <section className="lg:col-span-2 bg-[#0f172a] border border-slate-800 p-6 rounded-xl shadow">
                <div className="flex flex-wrap justify-between items-center gap-3 mb-4">
                  <div>
                    <h3 className="text-lg font-medium">Scan Viewer</h3>
                    {fileName && (
                      <p className="text-xs text-slate-400 truncate max-w-sm">
                        {fileName}
                      </p>
                    )}
                  </div>

                  <div className="flex gap-2">
                    {["original", "heatmap", "overlay"].map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setView(mode)}
                        className={`px-3 py-1.5 rounded-lg text-sm capitalize transition ${
                          view === mode
                            ? "bg-cyan-500 text-slate-950 font-medium"
                            : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                      >
                        {mode}
                      </button>
                    ))}
                  </div>
                </div>

                {loading && (
                  <p className="text-cyan-400 text-sm mb-4">
                    Analyzing image with ResNet-18 + Grad-CAM...
                  </p>
                )}

                {preview ? (
                  <div className="flex justify-center">
                    <div className="relative w-full max-w-[440px] aspect-square rounded-xl overflow-hidden border border-slate-700 bg-slate-950">
                      {(view === "original" || view === "overlay") && (
                        <img
                          src={preview}
                          alt="Uploaded histopathology patch"
                          className="absolute inset-0 w-full h-full object-cover"
                        />
                      )}

                      {(view === "heatmap" || view === "overlay") &&
                        heatmapSrc && (
                          <img
                            src={heatmapSrc}
                            alt="Grad-CAM activation heatmap"
                            className="absolute inset-0 w-full h-full object-cover"
                            style={{
                              opacity: view === "overlay" ? opacity : 1,
                            }}
                          />
                        )}
                    </div>
                  </div>
                ) : (
                  <div className="h-[360px] flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 text-slate-400">
                    <p className="text-sm">No image uploaded yet.</p>
                    <p className="text-xs text-slate-500 mt-1">
                      Supported formats: PNG, JPG, JPEG (max 10 MB)
                    </p>
                  </div>
                )}

                {view === "overlay" && heatmapSrc && (
                  <div className="mt-5">
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>Heatmap Opacity</span>
                      <span>{Math.round(opacity * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={opacity}
                      onChange={(e) => setOpacity(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                  </div>
                )}
              </section>

              {/* Detection Summary */}
              <section className="bg-[#111827] border border-slate-800 p-6 rounded-xl space-y-6 shadow">
                <h3 className="text-lg font-medium">Detection Summary</h3>

                {result ? (
                  <>
                    <div>
                      <p className="text-xs uppercase tracking-wider text-slate-400">
                        Prediction
                      </p>
                      <h4
                        className={`text-2xl font-bold mt-1 ${
                          isPositive ? "text-red-400" : "text-emerald-400"
                        }`}
                      >
                        {isPositive ? "IDC Positive" : "IDC Negative"}
                      </h4>
                    </div>

                    <div>
                      <div className="flex justify-between text-sm">
                        <span className="text-slate-400">Confidence</span>
                        <span className="text-cyan-300 font-semibold">
                          {(confidence * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="w-full bg-slate-800 rounded-full h-2 mt-2 overflow-hidden">
                        <div
                          className={`h-2 rounded-full transition-all ${
                            isPositive ? "bg-red-400" : "bg-emerald-400"
                          }`}
                          style={{ width: `${Math.min(confidence * 100, 100)}%` }}
                        />
                      </div>
                      <p className="text-xs text-slate-400 mt-1.5">
                        {confidenceLevel} confidence in predicted class
                      </p>
                    </div>

                    <div className="flex items-center justify-between text-sm">
                      <span className="text-slate-400">Risk Level</span>
                      <span
                        className={`px-3 py-1 rounded-full text-xs font-semibold ${
                          RISK_STYLES[riskLevel] || RISK_STYLES.Low
                        }`}
                      >
                        {riskLevel}
                      </span>
                    </div>

                    <div className="border-t border-slate-800 pt-4 space-y-2 text-xs text-slate-400">
                      <div className="flex justify-between">
                        <span>Positive Probability</span>
                        <span className="text-slate-200">
                          {(probability * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Decision Threshold</span>
                        <span className="text-slate-200">
                          {threshold.toFixed(2)}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span>Model</span>
                        <span className="text-slate-200">{result.model}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Inference Time</span>
                        <span className="text-slate-200">
                          {result.inference_time_ms} ms
                        </span>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={handleExportHeatmap}
                      className="w-full bg-slate-800 hover:bg-slate-700 border border-slate-700 text-sm py-2 rounded-lg transition"
                    >
                      Export Grad-CAM PNG
                    </button>
                  </>
                ) : (
                  <p className="text-sm text-slate-500">
                    Upload a histopathology patch to view classification results,
                    confidence scores, and Grad-CAM focus regions.
                  </p>
                )}
              </section>
            </div>

            {heatmapSrc && (
              <section className="bg-[#0f172a] border border-slate-800 p-6 rounded-xl shadow">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="text-lg font-medium">
                    Grad-CAM Activation Map
                  </h3>
                  <button
                    type="button"
                    onClick={handleExportHeatmap}
                    className="bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-medium text-sm px-3 py-1.5 rounded-lg transition"
                  >
                    Export PNG
                  </button>
                </div>

                <img
                  src={heatmapSrc}
                  alt="Standalone Grad-CAM activation map"
                  className="rounded-xl mx-auto h-[260px] object-contain border border-slate-800"
                />

                <div className="mt-4 max-w-md mx-auto">
                  <div className="flex justify-between text-xs text-slate-400 mb-1">
                    <span>Low activation</span>
                    <span>High activation</span>
                  </div>
                  <div className="h-2 bg-gradient-to-r from-blue-500 via-yellow-400 to-red-500 rounded-full" />
                </div>
              </section>
            )}
          </>
        )}

        {activeTab === "history" && (
          <section className="bg-[#0f172a] border border-slate-800 p-6 rounded-xl shadow">
            <div className="flex justify-between items-center mb-4">
              <div>
                <h2 className="text-2xl font-semibold">Session Scan History</h2>
                <p className="text-sm text-slate-400">
                  Scans analyzed during the current browser session.
                </p>
              </div>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={() => setHistory([])}
                  className="bg-slate-800 hover:bg-slate-700 text-sm px-3 py-1.5 rounded-lg transition"
                >
                  Clear History
                </button>
              )}
            </div>

            {history.length === 0 ? (
              <p className="text-sm text-slate-500 py-8 text-center">
                No scans analyzed yet. Upload a patch from the Dashboard tab.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 pr-4">Preview</th>
                      <th className="py-2 pr-4">File</th>
                      <th className="py-2 pr-4">Result</th>
                      <th className="py-2 pr-4">Confidence</th>
                      <th className="py-2 pr-4">Risk</th>
                      <th className="py-2 pr-4">Latency</th>
                      <th className="py-2">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {history.map((item) => (
                      <tr key={item.id}>
                        <td className="py-2.5 pr-4">
                          <img
                            src={item.preview}
                            alt={item.fileName}
                            className="w-11 h-11 rounded object-cover border border-slate-700"
                          />
                        </td>
                        <td className="py-2.5 pr-4 text-slate-300 max-w-[180px] truncate">
                          {item.fileName}
                        </td>
                        <td
                          className={`py-2.5 pr-4 font-medium ${
                            item.prediction === "Positive"
                              ? "text-red-400"
                              : "text-emerald-400"
                          }`}
                        >
                          {item.prediction}
                        </td>
                        <td className="py-2.5 pr-4">
                          {(item.confidence * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pr-4">
                          <span
                            className={`px-2 py-0.5 rounded-full text-xs ${
                              RISK_STYLES[item.riskLevel] || RISK_STYLES.Low
                            }`}
                          >
                            {item.riskLevel}
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 text-slate-400">
                          {item.inferenceMs} ms
                        </td>
                        <td className="py-2.5 text-slate-400">{item.time}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {activeTab === "about" && (
          <section className="bg-[#0f172a] border border-slate-800 p-6 rounded-xl shadow space-y-4 max-w-3xl">
            <h2 className="text-2xl font-semibold">About Sentinel Eye AI</h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Sentinel Eye AI is a research prototype for classifying breast
              histopathology image patches for Invasive Ductal Carcinoma (IDC)
              using a fine-tuned ResNet-18 convolutional neural network trained
              with Focal Loss to address class imbalance.
            </p>
            <div className="space-y-2 text-sm text-slate-300">
              <h3 className="font-semibold text-white">Key Details</h3>
              <ul className="list-disc list-inside space-y-1 text-slate-400">
                <li>Backbone: ResNet-18 with custom binary classification head</li>
                <li>Loss function: Focal Loss (alpha = 0.75, gamma = 2.5)</li>
                <li>Explainability: Grad-CAM on final residual block (layer4[-1])</li>
                <li>API: FastAPI + PyTorch inference with live latency reporting</li>
                <li>Frontend: React 19, Vite, and Tailwind CSS</li>
              </ul>
            </div>
            <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-4 text-xs text-amber-200 leading-relaxed">
              Disclaimer: This tool is built strictly for educational and
              research purposes and must not be used for clinical diagnosis or
              medical decision-making.
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
