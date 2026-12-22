"use client";

import Link from "next/link";
import { Fragment, useEffect, useMemo, useState } from "react";
import {
  UNIVERSE_OPTIONS,
  UniverseKey,
  describeUniverseSelection,
  toggleUniverseSelection,
} from "@/lib/universe";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

interface ParamSchema {
  label: string;
  type: "number" | "integer" | "boolean" | "select";
  default: number | boolean | string;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  options?: string[];
}

interface ScreenerMeta {
  id: string;
  name: string;
  description: string;
  mode?: "intraday" | "swing";
  schedule: {
    run_time: string;
    frequency: "once_daily" | "interval";
    interval_minutes: number;
    end_time: string;
  };
  params: Record<string, ParamSchema>;
}

interface ScreenerHit {
  time: string;
  symbol: string;
  side: string;
  price: number;
  vwap: number;
  gap_pct: number;
  score: number;
}

interface ScreenerDayResult {
  date: string;
  unique_stocks: number;
  total_triggers: number;
  hits: ScreenerHit[];
}

interface ScreenerSummary {
  trading_days: number;
  days_with_hits: number;
  total_unique_stocks: number;
  total_triggers: number;
  avg_stocks_per_day: number;
}

interface ChartCandle {
  timestamp: string;
  date: string;
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  vwap: number;
  ema_50: number;
}

interface ChartPayload {
  symbol: string;
  date: string;
  timeframe: "5m" | "1d";
  prev_date: string | null;
  next_date: string | null;
  candles: ChartCandle[];
}

function ScreenerChartPanel({
  payload,
  triggerDate,
  triggerTime,
  triggerPrice,
  timeframe,
  onTimeframeChange,
  loading,
  error,
}: {
  payload?: ChartPayload;
  triggerDate: string;
  triggerTime: string;
  triggerPrice: number;
  timeframe: "5m" | "1d";
  onTimeframeChange: (timeframe: "5m" | "1d") => void;
  loading: boolean;
  error?: string;
}) {
  const priceOnX = false;
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (loading) {
    return (
      <div className="rounded border border-slate-800 bg-slate-950 p-4 text-xs text-slate-400">
        Loading {timeframe === "1d" ? "daily" : "5m"} candlesticks around {triggerDate}...
      </div>
    );
  }
  if (error) {
    return (
      <div className="rounded border border-rose-800/50 bg-rose-950/30 p-3 text-xs text-rose-300">
        {error}
      </div>
    );
  }
  if (!payload || payload.candles.length === 0) {
    return (
      <div className="rounded border border-slate-800 bg-slate-950 p-4 text-xs text-slate-500">
        No candlestick data available for this timeframe.
      </div>
    );
  }

  const candles = payload.candles;
  const n = candles.length;
  const minP = Math.min(...candles.map((c) => c.low), triggerPrice);
  const maxP = Math.max(...candles.map((c) => c.high), triggerPrice);
  const padP = Math.max(0.5, (maxP - minP) * 0.06);
  const loP = minP - padP;
  const hiP = maxP + padP;
  const spanP = Math.max(0.01, hiP - loP);

  const daySplitIndices = candles.reduce<number[]>((indices, candle, idx) => {
    if (timeframe === "5m" && idx > 0 && candles[idx - 1].date !== candle.date) indices.push(idx);
    return indices;
  }, []);
  const trigIdx = candles.findIndex((c) => c.date === triggerDate && (timeframe === "1d" || c.time >= triggerTime));
  const activeCandle = hoverIdx !== null && candles[hoverIdx] ? candles[hoverIdx] : trigIdx >= 0 ? candles[trigIdx] : candles[n - 1];

  const W = 860;
  const H = 340;
  const padL = 20;
  const padR = 62;
  const padT = 26;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const pToCoord = (p: number) =>
    priceOnX ? padL + ((p - loP) / spanP) * plotW : padT + ((hiP - p) / spanP) * plotH;
  const iToCoord = (idx: number) =>
    priceOnX
      ? padT + ((idx + 0.5) / n) * plotH
      : padL + ((idx + 0.5) / n) * plotW;

  const step = plotW / Math.max(1, n);
  const bodyThickness = Math.max(2, Math.min(7, step * 0.65));

  const priceTicks = Array.from({ length: 6 }, (_, k) => loP + (spanP * k) / 5);
  const timeTickIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    const t = candles[i].time;
    if (timeframe === "1d" && i % Math.max(1, Math.ceil(n / 10)) === 0) {
      timeTickIndices.push(i);
    } else if (timeframe === "5m") {
      if (n > 160 ? t === "09:15" || t === "12:30" : t === "09:15" || t === "11:00" || t === "13:00" || t === "15:00") {
        timeTickIndices.push(i);
      }
    }
  }

  const vwapPoints = candles
    .map((c, idx) => (priceOnX ? `${pToCoord(c.vwap).toFixed(1)},${iToCoord(idx).toFixed(1)}` : `${iToCoord(idx).toFixed(1)},${pToCoord(c.vwap).toFixed(1)}`))
    .join(" ");
  const ema50Points = candles
    .map((c, idx) => (priceOnX ? `${pToCoord(c.ema_50).toFixed(1)},${iToCoord(idx).toFixed(1)}` : `${iToCoord(idx).toFixed(1)},${pToCoord(c.ema_50).toFixed(1)}`))
    .join(" ");

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-semibold text-white">{payload.symbol} • {timeframe === "1d" ? "Daily" : "5 min"} Candles</span>
          <span className="text-slate-400">
            {candles[0].date} → {candles[n - 1].date} ({n} {timeframe === "1d" ? "sessions" : "bars"})
          </span>
          <span className="rounded bg-sky-500/15 px-2 py-0.5 font-mono text-sky-300">
            Trigger: {triggerDate} {triggerTime} @ ₹{triggerPrice.toFixed(2)}
          </span>
        </div>
        <div className="flex items-center gap-3">
          {timeframe === "5m" && <span className="flex items-center gap-1 text-[11px] text-sky-300">
            <span className="inline-block h-0.5 w-3 bg-sky-400" /> VWAP
          </span>}
          <span className="flex items-center gap-1 text-[11px] text-amber-300">
            <span className="inline-block h-0.5 w-3 bg-amber-400" /> 50 EMA
          </span>
          <button
            type="button"
            onClick={() => onTimeframeChange(timeframe === "5m" ? "1d" : "5m")}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 hover:text-white"
          >
            Timeframe: {timeframe === "5m" ? "5 min" : "Daily"} · Switch to {timeframe === "5m" ? "Daily" : "5 min"}
          </button>
        </div>
      </div>

      {/* Hover / Active Candle Bar */}
      <div className="flex flex-wrap items-center gap-4 rounded bg-slate-900/70 px-3 py-1 font-mono text-[11px] text-slate-300">
        <span className="text-white">{activeCandle.date} {activeCandle.time}</span>
        <span>O: <b className="text-white">{activeCandle.open.toFixed(2)}</b></span>
        <span>H: <b className="text-emerald-300">{activeCandle.high.toFixed(2)}</b></span>
        <span>L: <b className="text-rose-300">{activeCandle.low.toFixed(2)}</b></span>
        <span>C: <b className={activeCandle.close >= activeCandle.open ? "text-emerald-300" : "text-rose-300"}>{activeCandle.close.toFixed(2)}</b></span>
        {timeframe === "5m" && <span>VWAP: <b className="text-sky-300">{activeCandle.vwap.toFixed(2)}</b></span>}
        <span>50EMA: <b className="text-amber-300">{activeCandle.ema_50.toFixed(2)}</b></span>
        <span>Vol: <b className="text-slate-200">{activeCandle.volume.toLocaleString()}</b></span>
      </div>

      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[680px] select-none rounded bg-slate-950">
          {/* Grid & Price Ticks */}
          {priceTicks.map((pt, k) => {
            const coord = pToCoord(pt);
            return priceOnX ? (
              <g key={`pt-${k}`}>
                <line x1={coord} y1={padT} x2={coord} y2={H - padB} stroke="#1e293b" strokeWidth="1" />
                <text x={coord} y={H - 12} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
                  {pt.toFixed(1)}
                </text>
              </g>
            ) : (
              <g key={`pt-${k}`}>
                <line x1={padL} y1={coord} x2={W - padR} y2={coord} stroke="#1e293b" strokeWidth="1" />
                <text x={W - padR + 4} y={coord + 3} textAnchor="start" fill="#94a3b8" fontSize="10" fontFamily="monospace">
                  {pt.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Time Ticks */}
          {timeTickIndices.map((idx) => {
            const coord = iToCoord(idx);
            const lbl = timeframe === "1d" ? candles[idx].date : `${candles[idx].date.slice(5)} ${candles[idx].time}`;
            return priceOnX ? (
              <g key={`tt-${idx}`}>
                <line x1={padL} y1={coord} x2={W - padR} y2={coord} stroke="#0f172a" strokeWidth="1" />
                <text x={padL - 6} y={coord + 3} textAnchor="end" fill="#94a3b8" fontSize="10" fontFamily="monospace">
                  {lbl}
                </text>
              </g>
            ) : (
              <g key={`tt-${idx}`}>
                <line x1={coord} y1={padT} x2={coord} y2={H - padB} stroke="#0f172a" strokeWidth="1" />
                <text x={coord} y={H - 12} textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="monospace">
                  {lbl}
                </text>
              </g>
            );
          })}

          {/* Axis Labels */}
          <text x={padL + plotW / 2} y={H - 1} textAnchor="middle" fill="#64748b" fontSize="10">
            {timeframe === "1d" ? "Date" : "Time (5m)"}
          </text>

          {/* Trading-session separators */}
          {daySplitIndices.map((splitIdx) => {
            const sep = priceOnX ? padT + (splitIdx / n) * plotH : padL + (splitIdx / n) * plotW;
            return priceOnX ? (
              <line key={`day-separator-${splitIdx}`} x1={padL} y1={sep} x2={W - padR} y2={sep} stroke="#475569" strokeDasharray="4 4" strokeWidth="1.2" />
            ) : (
              <line key={`day-separator-${splitIdx}`} x1={sep} y1={padT} x2={sep} y2={H - padB} stroke="#475569" strokeDasharray="4 4" strokeWidth="1.2" />
            );
          })}

          {/* Trigger Time Marker */}
          {trigIdx >= 0 && (() => {
            const tc = iToCoord(trigIdx);
            const pc = pToCoord(triggerPrice);
            return (
              <g>
                {priceOnX ? (
                  <line x1={padL} y1={tc} x2={W - padR} y2={tc} stroke="#38bdf8" strokeDasharray="3 3" strokeWidth="1.2" />
                ) : (
                  <line x1={tc} y1={padT} x2={tc} y2={H - padB} stroke="#38bdf8" strokeDasharray="3 3" strokeWidth="1.2" />
                )}
                <circle cx={priceOnX ? pc : tc} cy={priceOnX ? tc : pc} r="4.5" fill="#38bdf8" stroke="#0f172a" strokeWidth="1.5" />
              </g>
            );
          })()}

          {/* VWAP & 50 EMA Lines */}
          {timeframe === "5m" && <polyline fill="none" stroke="#38bdf8" strokeWidth="1.4" strokeOpacity="0.85" points={vwapPoints} />}
          <polyline fill="none" stroke="#f59e0b" strokeWidth="1.4" strokeOpacity="0.85" points={ema50Points} />

          {/* 5m Candlesticks */}
          {candles.map((c, idx) => {
            const isUp = c.close >= c.open;
            const color = isUp ? "#34d399" : "#fb7185";
            const tCoord = iToCoord(idx);
            const hiCoord = pToCoord(c.high);
            const loCoord = pToCoord(c.low);
            const opCoord = pToCoord(c.open);
            const clCoord = pToCoord(c.close);

            if (priceOnX) {
              const bx = Math.min(opCoord, clCoord);
              const bw = Math.max(1.5, Math.abs(clCoord - opCoord));
              return (
                <g key={c.timestamp} onMouseEnter={() => setHoverIdx(idx)} className="cursor-crosshair">
                  <rect x={padL} y={tCoord - step / 2} width={plotW} height={step} fill="transparent" />
                  <line x1={loCoord} y1={tCoord} x2={hiCoord} y2={tCoord} stroke={color} strokeWidth="1.2" />
                  <rect x={bx} y={tCoord - bodyThickness / 2} width={bw} height={bodyThickness} fill={color} rx="0.5" />
                </g>
              );
            }
            const by = Math.min(opCoord, clCoord);
            const bh = Math.max(1.5, Math.abs(clCoord - opCoord));
            return (
              <g key={c.timestamp} onMouseEnter={() => setHoverIdx(idx)} className="cursor-crosshair">
                <rect x={tCoord - step / 2} y={padT} width={step} height={plotH} fill="transparent" />
                <line x1={tCoord} y1={hiCoord} x2={tCoord} y2={loCoord} stroke={color} strokeWidth="1.2" />
                <rect x={tCoord - bodyThickness / 2} y={by} width={bodyThickness} height={bh} fill={color} rx="0.5" />
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

function ParamFields({
  schema,
  values,
  onChange,
}: {
  schema: Record<string, ParamSchema>;
  values: Record<string, number | boolean | string>;
  onChange: (key: string, val: number | boolean | string) => void;
}) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {Object.entries(schema).map(([key, spec]) => {
        const val = values[key] ?? spec.default;
        if (spec.type === "select") {
          return (
            <label key={key} className="block col-span-2">
              <span className="text-xs text-slate-400">{spec.label}</span>
              <select
                value={String(val)}
                onChange={(e) => onChange(key, e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white text-xs"
              >
                {(spec.options || []).map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>
          );
        }
        if (spec.type === "boolean") {
          return (
            <label key={key} className="flex items-center justify-between col-span-2 rounded border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-xs">
              <span className="text-slate-300">{spec.label}</span>
              <input
                type="checkbox"
                checked={Boolean(val)}
                onChange={(e) => onChange(key, e.target.checked)}
                className="h-4 w-4 accent-emerald-500"
              />
            </label>
          );
        }
        return (
          <label key={key} className="block">
            <span className="text-xs text-slate-400">{spec.label}</span>
            <input
              type="number"
              step={spec.step ?? (spec.type === "integer" ? 1 : 0.1)}
              min={spec.min ?? undefined}
              max={spec.max ?? undefined}
              value={Number(val)}
              onChange={(e) => onChange(key, Number(e.target.value))}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white text-xs"
            />
          </label>
        );
      })}
    </div>
  );
}

export default function ScreenerPage() {
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [tradeMode, setTradeMode] = useState<"intraday" | "swing">("intraday");
  const [screeners, setScreeners] = useState<ScreenerMeta[]>([]);
  const [screenerId, setScreenerId] = useState("upmoves");
  const [screenerParams, setScreenerParams] = useState<Record<string, number | boolean | string>>({});

  const [selectedUniverses, setSelectedUniverses] = useState<UniverseKey[]>(["nifty50"]);
  const [lookbackDays, setLookbackDays] = useState<number>(60);
  const [timelinePreset, setTimelinePreset] = useState<"30" | "60" | "250" | "500" | "custom">("60");

  const [loading, setLoading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressStage, setProgressStage] = useState("");
  const [error, setError] = useState("");

  const [summary, setSummary] = useState<ScreenerSummary | null>(null);
  const [days, setDays] = useState<ScreenerDayResult[]>([]);
  const [expandedDates, setExpandedDates] = useState<Record<string, boolean>>({});
  const [firstTriggerOnly, setFirstTriggerOnly] = useState(true);
  const [hideEmptyDays, setHideEmptyDays] = useState(false);

  const [openChartKey, setOpenChartKey] = useState<string | null>(null);
  const [chartCache, setChartCache] = useState<Record<string, ChartPayload>>({});
  const [chartTimeframe, setChartTimeframe] = useState<"5m" | "1d">("5m");
  const [chartLoadingKey, setChartLoadingKey] = useState<string | null>(null);
  const [chartError, setChartError] = useState<Record<string, string>>({});

  const modeScreeners = useMemo(
    () => screeners.filter((s) => (s.mode ?? "intraday") === tradeMode),
    [screeners, tradeMode]
  );

  const selectedScreener = useMemo(
    () => modeScreeners.find((s) => s.id === screenerId) || null,
    [modeScreeners, screenerId]
  );

  useEffect(() => {
    async function init() {
      try {
        const [hRes, cRes] = await Promise.all([
          fetch(`${API_BASE}/api/health`),
          fetch(`${API_BASE}/api/catalog`),
        ]);
        setBackendOk(hRes.ok);
        if (cRes.ok) {
          const data = await cRes.json();
          const scrs: ScreenerMeta[] = data.screeners || [];
          setScreeners(scrs);
          const initial = scrs.find((s) => s.id === "upmoves") || scrs.find((s) => (s.mode ?? "intraday") === "intraday") || scrs[0];
          if (initial) {
            setScreenerId(initial.id);
            const defaults: Record<string, number | boolean | string> = {};
            for (const [k, v] of Object.entries(initial.params)) defaults[k] = v.default;
            setScreenerParams(defaults);
          }
        }
      } catch {
        setBackendOk(false);
      }
    }
    init();
  }, []);

  function handleScreenerSelect(newId: string) {
    setScreenerId(newId);
    const meta = screeners.find((s) => s.id === newId);
    if (meta) {
      const defaults: Record<string, number | boolean | string> = {};
      for (const [k, v] of Object.entries(meta.params)) defaults[k] = v.default;
      setScreenerParams(defaults);
    }
  }

  function handleModeToggle(nextMode: "intraday" | "swing") {
    if (nextMode === tradeMode) return;
    setTradeMode(nextMode);
    const matching = screeners.filter((s) => (s.mode ?? "intraday") === nextMode);
    const nextScr =
      nextMode === "swing"
        ? matching.find((s) => s.id === "swing_trend_template") || matching[0]
        : matching.find((s) => s.id === "upmoves") || matching[0];
    if (nextScr) handleScreenerSelect(nextScr.id);
    if (nextMode === "swing") {
      setTimelinePreset("250");
      setLookbackDays(250);
    } else {
      setTimelinePreset("60");
      setLookbackDays(60);
    }
  }

  function toggleDay(dateStr: string) {
    setExpandedDates((prev) => ({ ...prev, [dateStr]: !prev[dateStr] }));
  }

  async function handleToggleChart(dateStr: string, timeStr: string, symbol: string) {
    const rowKey = `${dateStr}|${timeStr}|${symbol}`;
    if (openChartKey === rowKey) {
      setOpenChartKey(null);
      return;
    }
    setOpenChartKey(rowKey);
    setChartTimeframe("5m");
    await loadChart(dateStr, timeStr, symbol, rowKey, "5m");
  }

  async function loadChart(
    dateStr: string,
    timeStr: string,
    symbol: string,
    rowKey: string,
    timeframe: "5m" | "1d",
  ) {
    const cacheKey = `${symbol}|${dateStr}|${timeframe}`;
    if (chartCache[cacheKey]) return;

    setChartLoadingKey(rowKey);
    setChartError((prev) => ({ ...prev, [cacheKey]: "" }));
    try {
      const url = `${API_BASE}/api/candles/chart?symbol=${encodeURIComponent(symbol)}&date=${encodeURIComponent(dateStr)}&timeframe=${timeframe}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const payload: ChartPayload = await res.json();
      setChartCache((prev) => ({ ...prev, [cacheKey]: payload }));
    } catch (err) {
      setChartError((prev) => ({
        ...prev,
        [cacheKey]: err instanceof Error ? err.message : "Failed to load 5m chart",
      }));
    } finally {
      setChartLoadingKey(null);
    }
  }

  function handleChartTimeframeChange(
    dateStr: string,
    timeStr: string,
    symbol: string,
    timeframe: "5m" | "1d",
  ) {
    const rowKey = `${dateStr}|${timeStr}|${symbol}`;
    setChartTimeframe(timeframe);
    void loadChart(dateStr, timeStr, symbol, rowKey, timeframe);
  }

  async function handleRunScreener() {
    setLoading(true);
    setError("");
    setProgressPct(5);
    setProgressStage("Starting screener scan...");
    try {
      const daysVal = timelinePreset === "custom" ? Math.max(1, lookbackDays) : Number(timelinePreset);
      const startRes = await fetch(`${API_BASE}/api/screener/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trade_mode: tradeMode,
          screener_id: screenerId,
          screener_params: screenerParams,
          universe_names: selectedUniverses,
          universe_name: null,
          universe_limit: null,
          lookback_days: daysVal,
          timeframe: tradeMode === "swing" ? "1d" : "5m",
          use_sample_if_empty: true,
        }),
      });
      if (!startRes.ok) throw new Error(`HTTP ${startRes.status}`);
      const { job_id } = await startRes.json();

      while (true) {
        await new Promise((r) => setTimeout(r, 250));
        const stRes = await fetch(`${API_BASE}/api/screener/status/${job_id}`);
        if (!stRes.ok) throw new Error(`Status HTTP ${stRes.status}`);
        const job = await stRes.json();
        setProgressPct(job.progress_pct ?? 0);
        setProgressStage(job.stage ?? "Scanning...");

        if (job.status === "done" && job.result) {
          setSummary(job.result.summary || null);
          const dayRows: ScreenerDayResult[] = job.result.days || [];
          setDays(dayRows);
          setExpandedDates({});
          break;
        }
        if (job.status === "error") {
          throw new Error(job.error || "Screener scan failed");
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Screener scan failed");
    } finally {
      setLoading(false);
    }
  }

  const visibleDays = useMemo(
    () => (hideEmptyDays ? days.filter((d) => d.unique_stocks > 0) : days),
    [days, hideEmptyDays]
  );

  function getDisplayedHits(day: ScreenerDayResult): ScreenerHit[] {
    if (!firstTriggerOnly) return day.hits;
    const seen = new Set<string>();
    const out: ScreenerHit[] = [];
    for (const h of day.hits) {
      if (!seen.has(h.symbol)) {
        seen.add(h.symbol);
        out.push(h);
      }
    }
    return out;
  }

  return (
    <main className="mx-auto max-w-7xl px-4 py-6">
      {/* Header */}
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="text-2xl font-bold tracking-tight text-white">Screener Explorer</h1>
            <nav className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
              <Link href="/" className="rounded-md px-3 py-1 text-slate-400 hover:text-white transition">
                Backtest Studio
              </Link>
              <span className="rounded-md bg-emerald-600/30 px-3 py-1 font-semibold text-emerald-300">
                Screener
              </span>
            </nav>
          </div>
          <p className="mt-1 text-sm text-slate-400">
            Pure screener diagnostics — day-by-day filtered stocks with trigger time & price (no entries/exits).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
            <button
              type="button"
              onClick={() => handleModeToggle("intraday")}
              className={`rounded-md px-3 py-1 font-semibold transition ${
                tradeMode === "intraday" ? "bg-emerald-600/30 text-emerald-300" : "text-slate-400 hover:text-white"
              }`}
            >
              Intraday (5m)
            </button>
            <button
              type="button"
              onClick={() => handleModeToggle("swing")}
              className={`rounded-md px-3 py-1 font-semibold transition ${
                tradeMode === "swing" ? "bg-sky-600/30 text-sky-300" : "text-slate-400 hover:text-white"
              }`}
            >
              Swing (1D)
            </button>
          </div>
          <span
            className={`rounded-full px-3 py-1 font-medium ${
              backendOk === true
                ? "bg-emerald-500/15 text-emerald-400"
                : backendOk === false
                ? "bg-rose-500/15 text-rose-400"
                : "bg-slate-800 text-slate-400"
            }`}
          >
            {backendOk === true ? "API Connected" : backendOk === false ? "API Disconnected" : "Checking API..."}
          </span>
        </div>
      </header>

      {error && (
        <div className="mb-4 rounded-md border border-rose-700/50 bg-rose-950/50 px-4 py-2 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-4">
        {/* 1. Screener Strategy */}
        <section className="space-y-4 lg:col-span-1">
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-3 text-sm">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                1. Screener Strategy
              </h2>
              {selectedScreener && (
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                  {selectedScreener.schedule.frequency === "once_daily"
                    ? `@ ${selectedScreener.schedule.run_time} daily`
                    : `@ ${selectedScreener.schedule.run_time} every ${selectedScreener.schedule.interval_minutes}m -> ${selectedScreener.schedule.end_time}`}
                </span>
              )}
            </div>

            <select
              value={screenerId}
              onChange={(e) => handleScreenerSelect(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white"
            >
              {modeScreeners.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>

            {selectedScreener && (
              <p className="text-xs text-slate-400">{selectedScreener.description}</p>
            )}

            {selectedScreener && Object.keys(selectedScreener.params).length > 0 && (
              <ParamFields
                schema={selectedScreener.params}
                values={screenerParams}
                onChange={(k, v) => setScreenerParams((p) => ({ ...p, [k]: v }))}
              />
            )}

            {/* Universe & Timeline */}
            <div className="border-t border-slate-800 pt-3 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Universe</span>
                <span className="text-[11px] text-emerald-400">
                  {describeUniverseSelection(selectedUniverses)}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {UNIVERSE_OPTIONS.map((opt) => {
                  const active = selectedUniverses.includes(opt.key);
                  return (
                    <button
                      key={opt.key}
                      type="button"
                      onClick={() => setSelectedUniverses((prev) => toggleUniverseSelection(prev, opt.key))}
                      className={`rounded border px-2 py-1 text-center transition ${
                        active
                          ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                          : "border-slate-700 bg-slate-950 text-slate-400 hover:text-white"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => setSelectedUniverses(["all"])}
                  className={`col-span-2 rounded border px-2 py-1 text-center transition ${
                    selectedUniverses.includes("all")
                      ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                      : "border-slate-700 bg-slate-950 text-slate-400 hover:text-white"
                  }`}
                >
                  All (750)
                </button>
              </div>

              <span className="block pt-1 text-slate-400">Timeline (Trading Days)</span>
              <div className="grid grid-cols-4 gap-1.5">
                {(["30", "60", "250", "500"] as const).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => {
                      setTimelinePreset(preset);
                      setLookbackDays(Number(preset));
                    }}
                    className={`rounded border px-2 py-1 text-center transition ${
                      timelinePreset === preset
                        ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                        : "border-slate-700 bg-slate-950 text-slate-400 hover:text-white"
                    }`}
                  >
                    {preset}d
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setTimelinePreset("custom")}
                  className={`rounded border px-2.5 py-1 transition ${
                    timelinePreset === "custom"
                      ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                      : "border-slate-700 bg-slate-950 text-slate-400 hover:text-white"
                  }`}
                >
                  Custom
                </button>
                {timelinePreset === "custom" && (
                  <input
                    type="number"
                    min={1}
                    max={3650}
                    value={lookbackDays}
                    onChange={(e) => setLookbackDays(Number(e.target.value))}
                    className="w-24 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                  />
                )}
              </div>
            </div>

            <button
              type="button"
              onClick={handleRunScreener}
              disabled={loading}
              className="w-full rounded-md bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {loading ? `Scanning (${progressPct}%)...` : "Run Screener"}
            </button>

            {loading && (
              <div className="space-y-1">
                <div className="h-1.5 w-full overflow-hidden rounded bg-slate-800">
                  <div
                    className="h-full bg-emerald-500 transition-all"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-400">{progressStage}</p>
              </div>
            )}
          </div>
        </section>

        {/* 2. Results */}
        <section className="space-y-4 lg:col-span-3">
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-sky-400">
                2. Results — Day-by-Day Screener Matches
              </h2>
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={firstTriggerOnly}
                    onChange={(e) => setFirstTriggerOnly(e.target.checked)}
                    className="h-3.5 w-3.5 accent-emerald-500"
                  />
                  First Trigger / Stock
                </label>
                <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={hideEmptyDays}
                    onChange={(e) => setHideEmptyDays(e.target.checked)}
                    className="h-3.5 w-3.5 accent-emerald-500"
                  />
                  Only Days With Hits
                </label>
                {visibleDays.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      const allOpen = visibleDays.every((d) => expandedDates[d.date]);
                      if (allOpen) {
                        setExpandedDates({});
                      } else {
                        const next: Record<string, boolean> = {};
                        for (const d of visibleDays) next[d.date] = true;
                        setExpandedDates(next);
                      }
                    }}
                    className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-300 hover:text-white"
                  >
                    {visibleDays.every((d) => expandedDates[d.date]) ? "Collapse All" : "Expand All"}
                  </button>
                )}
              </div>
            </div>

            {summary && (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">Days Scanned</div>
                  <div className="mt-0.5 text-lg font-bold text-white">{summary.trading_days}</div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">Days With Matches</div>
                  <div className="mt-0.5 text-lg font-bold text-emerald-400">{summary.days_with_hits}</div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">Total Filtered (Unique/Day)</div>
                  <div className="mt-0.5 text-lg font-bold text-sky-400">{summary.total_unique_stocks}</div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/60 p-3">
                  <div className="text-[11px] text-slate-400">Avg Stocks / Day</div>
                  <div className="mt-0.5 text-lg font-bold text-white">{summary.avg_stocks_per_day}</div>
                </div>
              </div>
            )}

            {visibleDays.length === 0 ? (
              <div className="rounded border border-dashed border-slate-800 py-12 text-center text-sm text-slate-500">
                {loading
                  ? "Scanning historical candles..."
                  : "Select a Screener Strategy and click Run Screener to inspect day-by-day filtered stocks."}
              </div>
            ) : (
              <div className="divide-y divide-slate-800 rounded border border-slate-800 bg-slate-950/40">
                {visibleDays.map((day) => {
                  const isOpen = Boolean(expandedDates[day.date]);
                  const shownHits = getDisplayedHits(day);
                  return (
                    <div key={day.date}>
                      <button
                        type="button"
                        onClick={() => toggleDay(day.date)}
                        className="flex w-full items-center justify-between px-4 py-2.5 text-left text-sm hover:bg-slate-900/70 transition"
                      >
                        <div className="flex items-center gap-3">
                          <span className="w-4 text-xs text-slate-400">{isOpen ? "▼" : "▶"}</span>
                          <span className="font-mono font-semibold text-white">{day.date}</span>
                        </div>
                        <div className="flex items-center gap-2 text-xs">
                          <span
                            className={`rounded-full px-2.5 py-0.5 font-semibold ${
                              day.unique_stocks > 0
                                ? "bg-emerald-500/15 text-emerald-300"
                                : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            {day.unique_stocks} {day.unique_stocks === 1 ? "stock" : "stocks"} filtered
                          </span>
                          {!firstTriggerOnly && day.total_triggers !== day.unique_stocks && (
                            <span className="text-slate-400">({day.total_triggers} scan hits)</span>
                          )}
                        </div>
                      </button>

                      {isOpen && (
                        <div className="border-t border-slate-800/80 bg-slate-950/90 px-4 py-3">
                          {shownHits.length === 0 ? (
                            <p className="text-xs text-slate-500">No stocks matched on this day.</p>
                          ) : (
                            <div className="overflow-x-auto">
                              <table className="w-full text-left text-xs">
                                <thead>
                                  <tr className="border-b border-slate-800 text-slate-400">
                                    <th className="py-1.5 pr-4">Time</th>
                                    <th className="py-1.5 pr-4">Symbol</th>
                                    <th className="py-1.5 pr-4">Side</th>
                                    <th className="py-1.5 pr-4 text-right">Price (INR)</th>
                                    <th className="py-1.5 pr-4 text-right">VWAP</th>
                                    <th className="py-1.5 pr-4 text-right">Gap %</th>
                                    <th className="py-1.5 text-right">Score / RVOL</th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-800/60">
                                  {shownHits.map((hit, idx) => {
                                    const rowKey = `${day.date}|${hit.time}|${hit.symbol}`;
                                    const cacheKey = `${hit.symbol}|${day.date}|${chartTimeframe}`;
                                    const chartOpen = openChartKey === rowKey;
                                    return (
                                      <Fragment key={`${rowKey}-${idx}`}>
                                        <tr className="hover:bg-slate-900/50">
                                          <td className="py-1.5 pr-4">
                                            <button
                                              type="button"
                                              onClick={() => handleToggleChart(day.date, hit.time, hit.symbol)}
                                              className={`inline-flex items-center gap-1.5 rounded px-2 py-0.5 font-mono transition ${
                                                chartOpen
                                                  ? "bg-sky-500/25 text-sky-200"
                                                  : "text-sky-300 hover:bg-slate-800 hover:text-sky-200"
                                              }`}
                                              title="Expand chart and change its timeframe"
                                            >
                                              <span className="text-[10px]">{chartOpen ? "▼" : "▶"}</span>
                                              {hit.time}
                                            </button>
                                          </td>
                                          <td className="py-1.5 pr-4 font-semibold text-white">{hit.symbol}</td>
                                          <td className="py-1.5 pr-4">
                                            <span
                                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                                hit.side === "LONG"
                                                  ? "bg-emerald-500/20 text-emerald-300"
                                                  : "bg-rose-500/20 text-rose-300"
                                              }`}
                                            >
                                              {hit.side}
                                            </span>
                                          </td>
                                          <td className="py-1.5 pr-4 text-right font-mono text-white">
                                            {hit.price.toFixed(2)}
                                          </td>
                                          <td className="py-1.5 pr-4 text-right font-mono text-slate-300">
                                            {hit.vwap.toFixed(2)}
                                          </td>
                                          <td className="py-1.5 pr-4 text-right font-mono text-slate-300">
                                            {hit.gap_pct >= 0 ? `+${hit.gap_pct.toFixed(2)}%` : `${hit.gap_pct.toFixed(2)}%`}
                                          </td>
                                          <td className="py-1.5 text-right font-mono text-emerald-300">
                                            {hit.score.toFixed(2)}
                                          </td>
                                        </tr>
                                        {chartOpen && (
                                          <tr>
                                            <td colSpan={7} className="bg-slate-950/80 p-3">
                                              <ScreenerChartPanel
                                                payload={chartCache[cacheKey]}
                                                triggerDate={day.date}
                                                triggerTime={hit.time}
                                                triggerPrice={hit.price}
                                                timeframe={chartTimeframe}
                                                onTimeframeChange={(nextTimeframe) => handleChartTimeframeChange(day.date, hit.time, hit.symbol, nextTimeframe)}
                                                loading={chartLoadingKey === rowKey}
                                                error={chartError[cacheKey]}
                                              />
                                            </td>
                                          </tr>
                                        )}
                                      </Fragment>
                                    );
                                  })}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
