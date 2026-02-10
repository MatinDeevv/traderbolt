import { useState, useEffect, useRef, useCallback } from "react";

// ─── Simulated Neural Network (mirrors Python architecture in-browser) ───
const sigmoid = (x) => 1 / (1 + Math.exp(-Math.max(-500, Math.min(500, x))));
const leakyRelu = (x) => (x > 0 ? x : 0.01 * x);

class SimEngine {
  constructor() {
    this.price = 2650;
    this.tick = 0;
    this.prices = [];
    this.signals = [];
    this.trades = [];
    this.openPos = null;
    this.balance = 10000;
    this.equity = [];
    this.wins = 0;
    this.losses = 0;
    this.epsilon = 0.3;
    this.lr = 0.0005;
    this.indicators = {};
    this.neuronActivations = { feature: [], lstm: [], policy: [], value: [], risk: [] };
  }

  step() {
    this.tick++;
    const dt = 1 / (252 * 1440);
    const regime = Math.sin(this.tick * 0.0008) * 0.4;
    const vol = 0.0008 * (1 + Math.abs(regime) * 0.6);
    const shock = this._randn();
    const ret = (0.00001 + regime * 0.00003) * dt + vol * shock * Math.sqrt(dt);
    this.price *= 1 + ret;
    this.price = Math.max(2400, Math.min(2900, this.price));

    const noise = vol * this.price * 0.3;
    const o = this.price + this._randn() * noise * 0.5;
    const h = this.price + Math.abs(this._randn()) * noise;
    const l = this.price - Math.abs(this._randn()) * noise;
    const c = this.price;

    this.prices.push({ t: this.tick, o, h, l, c });
    if (this.prices.length > 300) this.prices.shift();

    this._computeIndicators();
    const signal = this._neuralPredict();

    // Check open position
    if (this.openPos) {
      const pnl = this.openPos.type === "BUY" ? c - this.openPos.entry : this.openPos.entry - c;
      this.openPos.unrealizedPnl = pnl * this.openPos.size * 100;

      if ((this.openPos.type === "BUY" && c <= this.openPos.sl) ||
          (this.openPos.type === "SELL" && c >= this.openPos.sl) ||
          (this.openPos.type === "BUY" && c >= this.openPos.tp) ||
          (this.openPos.type === "SELL" && c <= this.openPos.tp)) {
        const finalPnl = this.openPos.unrealizedPnl;
        this.balance += finalPnl;
        if (finalPnl > 0) this.wins++;
        else this.losses++;
        this.trades.push({
          ...this.openPos, exit: c, pnl: finalPnl, tick: this.tick,
          reason: (this.openPos.type === "BUY" ? c <= this.openPos.sl : c >= this.openPos.sl) ? "SL" : "TP"
        });
        this.openPos = null;
        this.epsilon = Math.max(0.02, this.epsilon * 0.9995);
        this.lr = Math.max(0.00001, this.lr * 0.9999);
      }
    }

    // Execute signal
    if (!this.openPos && signal.action !== "HOLD" && signal.confidence > 0.4) {
      const atr = this.indicators.atr || c * 0.005;
      const sl = signal.action === "BUY" ? c - atr * 2 : c + atr * 2;
      const tp = signal.action === "BUY" ? c + atr * 3 : c - atr * 3;
      this.openPos = { type: signal.action, entry: c, sl, tp, size: 0.1, tick: this.tick, unrealizedPnl: 0 };
    }

    this.equity.push({ t: this.tick, v: this.balance + (this.openPos?.unrealizedPnl || 0) });
    if (this.equity.length > 300) this.equity.shift();
    this.signals.push({ t: this.tick, ...signal });
    if (this.signals.length > 100) this.signals.shift();

    return { price: c, signal, tick: this.tick };
  }

  _computeIndicators() {
    const closes = this.prices.map((p) => p.c);
    const n = closes.length;
    if (n < 30) return;

    const sma = (p) => closes.slice(-p).reduce((a, b) => a + b, 0) / p;
    const sma20 = sma(20);
    const sma50 = n >= 50 ? sma(50) : sma20;

    // RSI
    const deltas = closes.slice(-15).map((v, i, a) => (i === 0 ? 0 : v - a[i - 1])).slice(1);
    const gains = deltas.filter((d) => d > 0);
    const losss = deltas.filter((d) => d < 0).map((d) => -d);
    const avgGain = gains.length ? gains.reduce((a, b) => a + b, 0) / 14 : 0;
    const avgLoss = losss.length ? losss.reduce((a, b) => a + b, 0) / 14 : 0.001;
    const rsi = 100 - 100 / (1 + avgGain / avgLoss);

    // ATR
    const highs = this.prices.slice(-15).map((p) => p.h);
    const lows = this.prices.slice(-15).map((p) => p.l);
    const trs = highs.slice(1).map((h, i) => Math.max(h - lows[i + 1], Math.abs(h - closes[n - 15 + i]), Math.abs(lows[i + 1] - closes[n - 15 + i])));
    const atr = trs.reduce((a, b) => a + b, 0) / trs.length;

    // Bollinger
    const std20 = Math.sqrt(closes.slice(-20).reduce((s, v) => s + (v - sma20) ** 2, 0) / 20);
    const bbUp = sma20 + 2 * std20;
    const bbLow = sma20 - 2 * std20;

    // MACD
    const ema = (p) => {
      let e = closes[Math.max(0, n - p)];
      const m = 2 / (p + 1);
      for (let i = Math.max(0, n - p) + 1; i < n; i++) e = (closes[i] - e) * m + e;
      return e;
    };
    const macdLine = ema(12) - ema(26);

    // Stochastic
    const h14 = Math.max(...this.prices.slice(-14).map((p) => p.h));
    const l14 = Math.min(...this.prices.slice(-14).map((p) => p.l));
    const stochK = h14 !== l14 ? ((closes[n - 1] - l14) / (h14 - l14)) * 100 : 50;

    this.indicators = { sma20, sma50, rsi, atr, bbUp, bbLow, bbMid: sma20, macd: macdLine, stochK };
  }

  _neuralPredict() {
    const c = this.prices[this.prices.length - 1]?.c || this.price;
    const ind = this.indicators;
    if (!ind.rsi) return { action: "HOLD", confidence: 0, probs: [0.33, 0.33, 0.34] };

    // Simulate feature extraction activations
    const features = [
      (c - (ind.sma20 || c)) / c * 100,
      (c - (ind.sma50 || c)) / c * 100,
      ((ind.rsi || 50) - 50) / 50,
      (ind.macd || 0) / c * 1000,
      ind.stochK ? (ind.stochK - 50) / 50 : 0,
      (ind.atr || 0) / c * 100,
      ind.bbUp ? (c - ind.bbLow) / (ind.bbUp - ind.bbLow) * 2 - 1 : 0,
      Math.sin(this.tick * 0.01) * 0.3,
    ];

    const featureAct = features.map((f) => leakyRelu(f * 0.8 + Math.random() * 0.1));
    const lstmAct = featureAct.map((f) => Math.tanh(f * 0.6 + Math.random() * 0.05));
    this.neuronActivations.feature = featureAct;
    this.neuronActivations.lstm = lstmAct;

    // Policy head
    let buyScore = features[0] * -2 + features[2] * -1.5 + features[4] * -1 + features[6] * -1;
    let sellScore = features[0] * 2 + features[2] * 1.5 + features[4] * 1 + features[6] * 1;
    let holdScore = 0.5 + Math.abs(features[2]) * -0.5;

    // Softmax
    const maxS = Math.max(buyScore, sellScore, holdScore);
    const expB = Math.exp(buyScore - maxS);
    const expS = Math.exp(sellScore - maxS);
    const expH = Math.exp(holdScore - maxS);
    const sumE = expB + expS + expH;
    const probs = [expB / sumE, expS / sumE, expH / sumE];

    this.neuronActivations.policy = probs;
    this.neuronActivations.value = [Math.tanh(buyScore - sellScore)];
    this.neuronActivations.risk = [sigmoid(features[5] * 2), sigmoid(features[5] * 3)];

    // Epsilon-greedy
    let actionIdx;
    if (Math.random() < this.epsilon) {
      actionIdx = Math.floor(Math.random() * 3);
    } else {
      actionIdx = probs.indexOf(Math.max(...probs));
    }

    const actions = ["BUY", "SELL", "HOLD"];
    return { action: actions[actionIdx], confidence: probs[actionIdx], probs };
  }

  _randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
}

// ─── Sparkline Mini Chart ───
const Spark = ({ data, color, w = 120, h = 32 }) => {
  if (!data.length) return null;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;
  const pts = data.map((v, i) => `${(i / (data.length - 1)) * w},${h - ((v - min) / range) * h}`).join(" ");
  return (
    <svg width={w} height={h} style={{ display: "block" }}>
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" />
    </svg>
  );
};

// ─── Neural Network Visualizer ───
const NeuralViz = ({ activations }) => {
  const layers = [
    { name: "Features", nodes: 8, act: activations.feature },
    { name: "LSTM", nodes: 6, act: activations.lstm },
    { name: "Policy", nodes: 3, act: activations.policy },
  ];

  return (
    <svg width="100%" height="140" viewBox="0 0 400 140">
      {layers.map((layer, li) => {
        const x = 60 + li * 140;
        return layer.act?.slice(0, layer.nodes).map((a, ni) => {
          const y = 20 + (ni / Math.max(1, layer.nodes - 1)) * 100;
          const intensity = Math.min(1, Math.abs(a || 0));
          const color = (a || 0) >= 0 ? `rgba(34,211,153,${0.2 + intensity * 0.8})` : `rgba(239,68,68,${0.2 + intensity * 0.8})`;
          // connections
          const nextLayer = layers[li + 1];
          return (
            <g key={`${li}-${ni}`}>
              {nextLayer?.act?.slice(0, nextLayer.nodes).map((_, nni) => {
                const nx = 60 + (li + 1) * 140;
                const ny = 20 + (nni / Math.max(1, nextLayer.nodes - 1)) * 100;
                return <line key={nni} x1={x} y1={y} x2={nx} y2={ny} stroke="rgba(148,163,184,0.08)" strokeWidth="0.5" />;
              })}
              <circle cx={x} cy={y} r={4 + intensity * 4} fill={color} />
            </g>
          );
        });
      })}
      {layers.map((layer, li) => (
        <text key={li} x={60 + li * 140} y={135} textAnchor="middle" fill="#64748b" fontSize="9" fontFamily="monospace">{layer.name}</text>
      ))}
    </svg>
  );
};

// ─── Price Chart (Canvas) ───
const PriceChart = ({ prices, openPos, indicators }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || prices.length < 2) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const data = prices.slice(-150);
    const allVals = data.flatMap((p) => [p.h, p.l]);
    if (indicators.bbUp) allVals.push(indicators.bbUp, indicators.bbLow);
    const min = Math.min(...allVals) - 1;
    const max = Math.max(...allVals) + 1;
    const range = max - min || 1;
    const yOf = (v) => H - 30 - ((v - min) / range) * (H - 50);
    const xOf = (i) => 40 + (i / (data.length - 1)) * (W - 60);

    // Grid
    ctx.strokeStyle = "rgba(148,163,184,0.06)";
    ctx.lineWidth = 0.5;
    for (let i = 0; i < 5; i++) {
      const y = 20 + (i / 4) * (H - 50);
      ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(W - 10, y); ctx.stroke();
      ctx.fillStyle = "#475569";
      ctx.font = "9px monospace";
      ctx.textAlign = "right";
      ctx.fillText((max - (i / 4) * range).toFixed(1), 38, y + 3);
    }

    // Bollinger Bands
    if (indicators.bbUp && data.length > 20) {
      ctx.fillStyle = "rgba(99,102,241,0.04)";
      ctx.beginPath();
      const last20 = data.slice(-20);
      last20.forEach((_, i) => {
        const x = xOf(data.length - 20 + i);
        ctx.lineTo(x, yOf(indicators.bbUp - (i / 20) * (indicators.bbUp - indicators.bbMid) * 0.3));
      });
      for (let i = last20.length - 1; i >= 0; i--) {
        const x = xOf(data.length - 20 + i);
        ctx.lineTo(x, yOf(indicators.bbLow + (i / 20) * (indicators.bbMid - indicators.bbLow) * 0.3));
      }
      ctx.fill();
    }

    // Candlesticks
    const candleW = Math.max(1, (W - 60) / data.length * 0.6);
    data.forEach((p, i) => {
      const x = xOf(i);
      const bullish = p.c >= p.o;
      ctx.fillStyle = bullish ? "#22d3a0" : "#ef4444";
      ctx.strokeStyle = bullish ? "#22d3a0" : "#ef4444";
      ctx.lineWidth = 0.8;

      // Wick
      ctx.beginPath();
      ctx.moveTo(x, yOf(p.h));
      ctx.lineTo(x, yOf(p.l));
      ctx.stroke();

      // Body
      const top = yOf(Math.max(p.o, p.c));
      const bot = yOf(Math.min(p.o, p.c));
      ctx.fillRect(x - candleW / 2, top, candleW, Math.max(1, bot - top));
    });

    // SMA lines
    if (data.length >= 20) {
      [{ p: 20, c: "#6366f1" }, { p: 50, c: "#f59e0b" }].forEach(({ p, c: color }) => {
        if (data.length < p) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        for (let i = p - 1; i < data.length; i++) {
          const avg = data.slice(i - p + 1, i + 1).reduce((s, d) => s + d.c, 0) / p;
          const method = i === p - 1 ? "moveTo" : "lineTo";
          ctx[method](xOf(i), yOf(avg));
        }
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }

    // Open position marker
    if (openPos) {
      const y = yOf(openPos.entry);
      ctx.strokeStyle = openPos.type === "BUY" ? "#22d3a0" : "#ef4444";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(40, y); ctx.lineTo(W - 10, y); ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = openPos.type === "BUY" ? "#22d3a0" : "#ef4444";
      ctx.font = "bold 9px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${openPos.type} @ ${openPos.entry.toFixed(2)}`, 44, y - 5);

      // SL/TP
      ctx.strokeStyle = "#ef444480";
      ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(40, yOf(openPos.sl)); ctx.lineTo(W - 10, yOf(openPos.sl)); ctx.stroke();
      ctx.strokeStyle = "#22d3a080";
      ctx.beginPath(); ctx.moveTo(40, yOf(openPos.tp)); ctx.lineTo(W - 10, yOf(openPos.tp)); ctx.stroke();
      ctx.setLineDash([]);
    }

    // Current price label
    const lastP = data[data.length - 1].c;
    const ly = yOf(lastP);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(W - 65, ly - 8, 58, 16);
    ctx.strokeStyle = "#22d3a0";
    ctx.lineWidth = 1;
    ctx.strokeRect(W - 65, ly - 8, 58, 16);
    ctx.fillStyle = "#22d3a0";
    ctx.font = "bold 9px monospace";
    ctx.textAlign = "center";
    ctx.fillText(lastP.toFixed(2), W - 36, ly + 3);
  }, [prices, openPos, indicators]);

  return <canvas ref={canvasRef} width={700} height={280} style={{ width: "100%", height: "280px" }} />;
};

// ─── Main Dashboard ───
export default function TradingDashboard() {
  const [engine] = useState(() => new SimEngine());
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(50);
  const [state, setState] = useState({
    price: 2650, tick: 0, signal: { action: "HOLD", confidence: 0, probs: [0.33, 0.33, 0.34] },
    prices: [], equity: [], trades: [], openPos: null, balance: 10000,
    indicators: {}, wins: 0, losses: 0, epsilon: 0.3, lr: 0.0005,
    neuronActivations: { feature: [], lstm: [], policy: [], value: [], risk: [] },
  });
  const intervalRef = useRef(null);

  const tick = useCallback(() => {
    const result = engine.step();
    setState({
      price: result.price,
      tick: engine.tick,
      signal: result.signal,
      prices: [...engine.prices],
      equity: [...engine.equity],
      trades: [...engine.trades],
      openPos: engine.openPos ? { ...engine.openPos } : null,
      balance: engine.balance,
      indicators: { ...engine.indicators },
      wins: engine.wins,
      losses: engine.losses,
      epsilon: engine.epsilon,
      lr: engine.lr,
      neuronActivations: { ...engine.neuronActivations },
    });
  }, [engine]);

  useEffect(() => {
    if (running) {
      intervalRef.current = setInterval(tick, Math.max(10, 200 - speed * 1.8));
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [running, speed, tick]);

  const totalTrades = state.wins + state.losses;
  const winRate = totalTrades > 0 ? (state.wins / totalTrades) * 100 : 0;
  const pnl = state.balance - 10000;
  const equityVals = state.equity.map((e) => e.v);
  const priceVals = state.prices.map((p) => p.c);
  const actionColor = { BUY: "#22d3a0", SELL: "#ef4444", HOLD: "#94a3b8" };

  return (
    <div style={{
      background: "#0a0e17", color: "#e2e8f0", minHeight: "100vh", fontFamily: "'JetBrains Mono', 'SF Mono', 'Fira Code', monospace",
      padding: "16px", maxWidth: "1200px", margin: "0 auto",
    }}>
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16, borderBottom: "1px solid #1e293b", paddingBottom: 12 }}>
        <div>
          <div style={{ fontSize: 11, color: "#64748b", letterSpacing: 3, textTransform: "uppercase" }}>Neural Trading System</div>
          <div style={{ fontSize: 24, fontWeight: 700, color: "#f1f5f9", display: "flex", alignItems: "baseline", gap: 8 }}>
            XAU/USD <span style={{ fontSize: 20, color: pnl >= 0 ? "#22d3a0" : "#ef4444" }}>${state.price.toFixed(2)}</span>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <div style={{ fontSize: 10, color: "#475569" }}>Speed</div>
          <input type="range" min={1} max={100} value={speed} onChange={(e) => setSpeed(+e.target.value)}
            style={{ width: 80, accentColor: "#6366f1" }} />
          <button onClick={() => setRunning(!running)} style={{
            background: running ? "#dc2626" : "#22d3a0", color: "#0a0e17", border: "none", padding: "8px 20px",
            borderRadius: 4, fontWeight: 700, fontSize: 12, cursor: "pointer", fontFamily: "inherit", letterSpacing: 1,
          }}>
            {running ? "■ STOP" : "▶ START"}
          </button>
          <button onClick={tick} disabled={running} style={{
            background: "#1e293b", color: "#94a3b8", border: "1px solid #334155", padding: "8px 12px",
            borderRadius: 4, fontSize: 11, cursor: running ? "default" : "pointer", fontFamily: "inherit", opacity: running ? 0.4 : 1,
          }}>
            STEP
          </button>
        </div>
      </div>

      {/* Stats Row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: 8, marginBottom: 12 }}>
        {[
          { label: "Balance", value: `$${state.balance.toFixed(2)}`, color: "#f1f5f9", sub: <Spark data={equityVals.slice(-60)} color={pnl >= 0 ? "#22d3a0" : "#ef4444"} w={80} h={20} /> },
          { label: "PnL", value: `${pnl >= 0 ? "+" : ""}$${pnl.toFixed(2)}`, color: pnl >= 0 ? "#22d3a0" : "#ef4444" },
          { label: "Trades", value: totalTrades, color: "#f1f5f9" },
          { label: "Win Rate", value: `${winRate.toFixed(1)}%`, color: winRate >= 50 ? "#22d3a0" : "#ef4444" },
          { label: "Epsilon", value: state.epsilon.toFixed(4), color: "#a78bfa" },
          { label: "Learn Rate", value: state.lr.toFixed(6), color: "#38bdf8" },
        ].map((s, i) => (
          <div key={i} style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 6, padding: "10px 12px" }}>
            <div style={{ fontSize: 9, color: "#64748b", textTransform: "uppercase", letterSpacing: 1.5 }}>{s.label}</div>
            <div style={{ fontSize: 16, fontWeight: 700, color: s.color, marginTop: 2 }}>{s.value}</div>
            {s.sub && <div style={{ marginTop: 4 }}>{s.sub}</div>}
          </div>
        ))}
      </div>

      {/* Main Content */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 12 }}>
        {/* Left Column */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Chart */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 10, color: "#64748b", marginBottom: 8, letterSpacing: 1.5, textTransform: "uppercase" }}>
              Price Action — Tick #{state.tick}
            </div>
            <PriceChart prices={state.prices} openPos={state.openPos} indicators={state.indicators} />
          </div>

          {/* Neural Network Viz */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 10, color: "#64748b", marginBottom: 4, letterSpacing: 1.5, textTransform: "uppercase" }}>
              Neural Activations
            </div>
            <NeuralViz activations={state.neuronActivations} />
          </div>

          {/* Signal + Indicators */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>Current Signal</div>
              <div style={{
                fontSize: 28, fontWeight: 900, color: actionColor[state.signal.action],
                textShadow: `0 0 20px ${actionColor[state.signal.action]}40`,
              }}>
                {state.signal.action}
              </div>
              <div style={{ fontSize: 11, color: "#94a3b8", marginTop: 4 }}>
                Confidence: <span style={{ color: "#f1f5f9", fontWeight: 700 }}>{(state.signal.confidence * 100).toFixed(1)}%</span>
              </div>
              <div style={{ marginTop: 8, display: "flex", gap: 4 }}>
                {["BUY", "SELL", "HOLD"].map((a, i) => (
                  <div key={a} style={{ flex: 1 }}>
                    <div style={{ height: 4, borderRadius: 2, background: "#1e293b", overflow: "hidden" }}>
                      <div style={{
                        height: "100%", width: `${(state.signal.probs?.[i] || 0) * 100}%`,
                        background: actionColor[a], borderRadius: 2, transition: "width 0.3s",
                      }} />
                    </div>
                    <div style={{ fontSize: 8, color: "#64748b", marginTop: 2, textAlign: "center" }}>{a}</div>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
              <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>Indicators</div>
              {[
                { label: "RSI(14)", value: state.indicators.rsi?.toFixed(1), warn: state.indicators.rsi > 70 || state.indicators.rsi < 30 },
                { label: "MACD", value: state.indicators.macd?.toFixed(3) },
                { label: "ATR(14)", value: state.indicators.atr?.toFixed(2) },
                { label: "Stoch %K", value: state.indicators.stochK?.toFixed(1) },
                { label: "SMA(20)", value: state.indicators.sma20?.toFixed(2) },
              ].map((ind) => (
                <div key={ind.label} style={{ display: "flex", justifyContent: "space-between", fontSize: 10, padding: "3px 0", borderBottom: "1px solid #1e293b15" }}>
                  <span style={{ color: "#64748b" }}>{ind.label}</span>
                  <span style={{ color: ind.warn ? "#f59e0b" : "#e2e8f0", fontWeight: 600 }}>{ind.value || "—"}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right Column */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {/* Open Position */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>Open Position</div>
            {state.openPos ? (
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 18, fontWeight: 900, color: actionColor[state.openPos.type] }}>{state.openPos.type}</span>
                  <span style={{ fontSize: 14, fontWeight: 700, color: state.openPos.unrealizedPnl >= 0 ? "#22d3a0" : "#ef4444" }}>
                    {state.openPos.unrealizedPnl >= 0 ? "+" : ""}${state.openPos.unrealizedPnl.toFixed(2)}
                  </span>
                </div>
                <div style={{ marginTop: 6, fontSize: 10, color: "#94a3b8" }}>
                  <div>Entry: <span style={{ color: "#f1f5f9" }}>${state.openPos.entry.toFixed(2)}</span></div>
                  <div>SL: <span style={{ color: "#ef4444" }}>${state.openPos.sl.toFixed(2)}</span> &nbsp;TP: <span style={{ color: "#22d3a0" }}>${state.openPos.tp.toFixed(2)}</span></div>
                  <div>Size: <span style={{ color: "#f1f5f9" }}>{state.openPos.size} lots</span></div>
                </div>
              </div>
            ) : (
              <div style={{ color: "#475569", fontSize: 11, fontStyle: "italic" }}>No open position</div>
            )}
          </div>

          {/* Equity Curve */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>Equity Curve</div>
            <Spark data={equityVals.slice(-100)} color={pnl >= 0 ? "#22d3a0" : "#ef4444"} w={290} h={60} />
          </div>

          {/* Architecture */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12 }}>
            <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>Architecture</div>
            {[
              { name: "Feature Net", desc: "Dense(30→64) → Dense(64→64)", color: "#6366f1" },
              { name: "LSTM", desc: "Cell(64→128) gated memory", color: "#8b5cf6" },
              { name: "Attention", desc: "4-head self-attention", color: "#a78bfa" },
              { name: "Policy Head", desc: "Dense→Dense→Softmax(3)", color: "#22d3a0" },
              { name: "Value Head", desc: "Dense→Dense→Tanh(1)", color: "#38bdf8" },
              { name: "Risk Head", desc: "Dense→Dense→Sigmoid(3)", color: "#f59e0b" },
            ].map((net) => (
              <div key={net.name} style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 0", borderBottom: "1px solid #1e293b15" }}>
                <div style={{ width: 6, height: 6, borderRadius: "50%", background: net.color, flexShrink: 0 }} />
                <div>
                  <div style={{ fontSize: 10, fontWeight: 700, color: "#e2e8f0" }}>{net.name}</div>
                  <div style={{ fontSize: 8, color: "#64748b" }}>{net.desc}</div>
                </div>
              </div>
            ))}
          </div>

          {/* Trade Log */}
          <div style={{ background: "#0f1724", border: "1px solid #1e293b", borderRadius: 8, padding: 12, flex: 1, minHeight: 0, overflow: "hidden" }}>
            <div style={{ fontSize: 10, color: "#64748b", letterSpacing: 1.5, textTransform: "uppercase", marginBottom: 8 }}>
              Trade Log ({state.trades.length})
            </div>
            <div style={{ maxHeight: 200, overflowY: "auto" }}>
              {state.trades.slice(-15).reverse().map((t, i) => (
                <div key={i} style={{
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                  padding: "4px 0", borderBottom: "1px solid #1e293b15", fontSize: 10,
                }}>
                  <span style={{ color: actionColor[t.type], fontWeight: 700 }}>{t.type}</span>
                  <span style={{ color: "#64748b" }}>${t.entry.toFixed(1)}→${t.exit.toFixed(1)}</span>
                  <span style={{ color: t.pnl >= 0 ? "#22d3a0" : "#ef4444", fontWeight: 600 }}>
                    {t.pnl >= 0 ? "+" : ""}${t.pnl.toFixed(2)}
                  </span>
                  <span style={{
                    fontSize: 8, padding: "1px 4px", borderRadius: 3,
                    background: t.reason === "TP" ? "#22d3a020" : "#ef444420",
                    color: t.reason === "TP" ? "#22d3a0" : "#ef4444",
                  }}>
                    {t.reason}
                  </span>
                </div>
              ))}
              {state.trades.length === 0 && (
                <div style={{ color: "#475569", fontSize: 10, fontStyle: "italic" }}>No trades yet</div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div style={{ marginTop: 12, fontSize: 9, color: "#334155", textAlign: "center", letterSpacing: 1 }}>
        OPEN NEURAL ARCHITECTURE • REAL-TIME LEARNING • {state.tick} TICKS PROCESSED
      </div>
    </div>
  );
}
