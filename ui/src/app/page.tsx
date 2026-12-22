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
  engine_kind?: "intraday" | "daily_swing" | "intraday_swing";
  schedule: {
    run_time: string;
    frequency: "once_daily" | "interval";
    interval_minutes: number;
    end_time: string;
  };
  params: Record<string, ParamSchema>;
}

interface StrategyMeta {
  id: string;
  name: string;
  description: string;
  mode?: "intraday" | "swing";
  engine_kind?: "intraday" | "daily_swing" | "intraday_swing";
  supports_sl_method?: boolean;
  params: Record<string, ParamSchema>;
}

interface SlMethodMeta {
  id: string;
  name: string;
  description?: string;
  modes?: string[];
}

interface BacktestSummary {
  initial_capital: number;
  final_capital: number;
  total_trades: number;
  trading_days: number;
  avg_trades_per_day: number;
  win_rate_pct: number;
  profit_factor: number;
  gross_pnl: number;
  total_charges: number;
  net_pnl: number;
  max_drawdown_pct: number;
  annualized_return_pct?: number;
  xirr_pct?: number;
  nifty_return_pct?: number;
  nifty_annualized_pct?: number;
}

interface EquityPoint {
  trade_num: number;
  date: string;
  symbol: string;
  equity: number;
  nifty_equity?: number | null;
  net_pnl: number;
}

interface TradeItem {
  date: string;
  symbol: string;
  direction: "LONG" | "SHORT";
  strategy: string;
  entry_time: string;
  exit_time: string;
  entry_price: number;
  stop_loss?: number;
  exit_price: number;
  quantity: number;
  exit_reason: string;
  gross_pnl: number;
  charges: number;
  net_pnl: number;
  mfe_r?: number;
  mae_r?: number;
  bars_held?: number;
  entry_rvol?: number;
}

interface TradeChartCandle {
  timestamp: string;
  date: string;
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

interface TradeChartPayload {
  symbol: string;
  timeframe: "5m" | "1d";
  stop_loss: number | null;
  candles: TradeChartCandle[];
}

interface BreakdownBucket {
  trades: number;
  win_rate_pct: number;
  gross_pnl: number;
  charges: number;
  net_pnl: number;
}

interface Breakdowns {
  by_exit_reason: Record<string, BreakdownBucket>;
  by_strategy_direction: Record<string, BreakdownBucket>;
  by_entry_hour: Record<string, BreakdownBucket>;
  avg_mfe_r: number;
  avg_mae_r: number;
}

interface ExperimentRecord {
  version: string;
  created_at: string;
  hypothesis: string;
  params: Record<string, unknown>;
  summary: BacktestSummary;
  breakdowns: Breakdowns;
}

function EquityChart({
  data,
  initialCapital,
  niftyReturnPct,
}: {
  data: EquityPoint[];
  initialCapital: number;
  niftyReturnPct?: number;
}) {
  const [logScale, setLogScale] = useState(false);

  const { path, niftyPath, baselineY, minEq, maxEq } = useMemo(() => {
    if (data.length < 2) {
      return { path: "", niftyPath: "", baselineY: 100, minEq: initialCapital, maxEq: initialCapital };
    }
    const width = 800;
    const height = 220;
    const pad = 16;
    const equities = data.map((d) => d.equity);
    const niftyValues = data
      .map((d) => d.nifty_equity)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    const minVal = Math.min(...equities, ...niftyValues, initialCapital);
    const maxVal = Math.max(...equities, ...niftyValues, initialCapital);
    const mapY = (v: number) => (logScale ? Math.log10(Math.max(1, v)) : v);
    const minMapped = mapY(minVal);
    const maxMapped = mapY(maxVal);
    const span = maxMapped - minMapped || 1;

    const pts = data.map((d, i) => {
      const x = pad + (i / (data.length - 1)) * (width - pad * 2);
      const y = height - pad - ((mapY(d.equity) - minMapped) / span) * (height - pad * 2);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const nPts: string[] = [];
    data.forEach((d, i) => {
      if (typeof d.nifty_equity === "number" && Number.isFinite(d.nifty_equity)) {
        const x = pad + (i / (data.length - 1)) * (width - pad * 2);
        const y = height - pad - ((mapY(d.nifty_equity) - minMapped) / span) * (height - pad * 2);
        nPts.push(`${nPts.length === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
      }
    });

    const baseY = height - pad - ((mapY(initialCapital) - minMapped) / span) * (height - pad * 2);
    return { path: pts.join(" "), niftyPath: nPts.join(" "), baselineY: baseY, minEq: minVal, maxEq: maxVal };
  }, [data, initialCapital, logScale]);

  if (data.length < 2) {
    return (
      <div className="flex h-56 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 text-sm text-slate-400">
        Run a backtest to view the equity curve.
      </div>
    );
  }

  const lastEquity = data[data.length - 1]?.equity ?? initialCapital;
  const strokeColor = lastEquity >= initialCapital ? "#10b981" : "#f43f5e";
  const stratRetPct = initialCapital > 0 ? ((lastEquity / initialCapital - 1) * 100).toFixed(2) : "0.00";

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <div className="flex items-center gap-4">
          <span>Equity Curve (Net After Charges & Slippage)</span>
          <span className="flex items-center gap-1.5 text-slate-300">
            <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: strokeColor }} />
            Strategy ({Number(stratRetPct) >= 0 ? `+${stratRetPct}%` : `${stratRetPct}%`})
          </span>
          {niftyPath && (
            <span className="flex items-center gap-1.5 text-sky-300">
              <span className="inline-block h-2 w-2 rounded-full bg-sky-400" />
              Nifty 50
              {niftyReturnPct != null && ` (${niftyReturnPct >= 0 ? `+${niftyReturnPct}%` : `${niftyReturnPct}%`})`}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3">
          <span>
            Range: INR {minEq.toLocaleString("en-IN")} – {maxEq.toLocaleString("en-IN")}
          </span>
          <button
            type="button"
            onClick={() => setLogScale((prev) => !prev)}
            className={`rounded border px-2 py-0.5 text-[11px] font-medium transition ${
              logScale
                ? "border-emerald-500/70 bg-emerald-500/20 text-emerald-300"
                : "border-slate-700 bg-slate-800/80 text-slate-300 hover:border-slate-500 hover:text-white"
            }`}
          >
            Log Scale {logScale ? "ON" : "OFF"}
          </button>
        </div>
      </div>
      <svg viewBox="0 0 800 220" className="h-56 w-full">
        <line
          x1="16"
          y1={baselineY}
          x2="784"
          y2={baselineY}
          stroke="#475569"
          strokeDasharray="4 4"
          strokeWidth="1"
        />
        {niftyPath && (
          <path d={niftyPath} fill="none" stroke="#38bdf8" strokeWidth="2" strokeLinejoin="round" opacity="0.9" />
        )}
        <path d={path} fill="none" stroke={strokeColor} strokeWidth="2.5" strokeLinejoin="round" />
      </svg>
    </div>
  );
}

function TradeChartPanel({
  trade,
  payload,
  loading,
  error,
}: {
  trade: TradeItem;
  payload?: TradeChartPayload;
  loading: boolean;
  error?: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (loading) return <div className="p-4 text-xs text-slate-400">Loading trade candles…</div>;
  if (error) return <div className="p-4 text-xs text-rose-300">{error}</div>;
  if (!payload || payload.candles.length === 0) return <div className="p-4 text-xs text-slate-400">No candles available for this trade.</div>;

  const candles = payload.candles;
  const n = candles.length;
  const stopLoss = payload.stop_loss ?? trade.stop_loss;
  const entryDate = trade.entry_time.slice(0, 10);
  const exitDate = trade.exit_time.slice(0, 10);
  const findMarker = (dateValue: string, timestamp: string) => {
    if (payload.timeframe === "1d") return candles.findIndex((c) => c.date >= dateValue.slice(0, 10));
    const target = Date.parse(timestamp);
    const exactOrNext = candles.findIndex((c) => Date.parse(c.timestamp) >= target);
    return exactOrNext >= 0 ? exactOrNext : n - 1;
  };
  const entryIdx = findMarker(entryDate, trade.entry_time);
  const exitIdx = findMarker(exitDate, trade.exit_time);
  const minPrice = Math.min(...candles.map((c) => c.low), trade.entry_price, trade.exit_price, ...(stopLoss == null ? [] : [stopLoss]));
  const maxPrice = Math.max(...candles.map((c) => c.high), trade.entry_price, trade.exit_price, ...(stopLoss == null ? [] : [stopLoss]));
  const padPrice = Math.max(0.5, (maxPrice - minPrice) * 0.07);
  const lowPrice = minPrice - padPrice;
  const highPrice = maxPrice + padPrice;
  const W = 1000;
  const H = 400;
  const padL = 24;
  const padR = 72;
  const padT = 24;
  const padB = 40;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const x = (idx: number) => padL + ((idx + 0.5) / Math.max(1, n)) * plotW;
  const y = (price: number) => padT + ((highPrice - price) / Math.max(0.01, highPrice - lowPrice)) * plotH;
  const step = plotW / Math.max(1, n);
  const bodyW = Math.max(1.5, Math.min(7, step * 0.65));
  const activeCandle = candles[hoverIdx ?? entryIdx] ?? candles[0];

  return (
    <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-3">
          <span className="font-semibold text-white">{trade.symbol} • {payload.timeframe} candles</span>
          <span className="text-slate-400">{candles[0].date} → {candles[n - 1].date} ({n} bars)</span>
        </div>
        <div className="flex flex-wrap gap-3 font-mono">
          <span className="text-emerald-300">Entry ₹{trade.entry_price.toFixed(2)}</span>
          {stopLoss != null ? <span className="text-amber-300">SL ₹{stopLoss.toFixed(2)}</span> : <span className="text-amber-300">SL unavailable in this saved run</span>}
          <span className="text-rose-300">Exit ₹{trade.exit_price.toFixed(2)}</span>
        </div>
      </div>
      <div className="flex flex-wrap gap-3 rounded bg-slate-900/70 px-3 py-1 font-mono text-[11px] text-slate-300">
        <span className="text-white">{activeCandle.date} {activeCandle.time}</span>
        <span>O: {activeCandle.open.toFixed(2)}</span><span>H: {activeCandle.high.toFixed(2)}</span>
        <span>L: {activeCandle.low.toFixed(2)}</span><span>C: {activeCandle.close.toFixed(2)}</span>
        <span>Vol: {activeCandle.volume.toLocaleString()}</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[760px] rounded bg-slate-950">
        {Array.from({ length: 5 }, (_, i) => {
          const price = lowPrice + ((highPrice - lowPrice) * i) / 4;
          const py = y(price);
          return <g key={`grid-${i}`}><line x1={padL} y1={py} x2={W - padR} y2={py} stroke="#1e293b" /><text x={W - padR + 5} y={py + 3} fill="#94a3b8" fontSize="10">{price.toFixed(2)}</text></g>;
        })}
        {candles.map((c, idx) => {
          const cx = x(idx);
          const up = c.close >= c.open;
          const color = up ? "#34d399" : "#fb7185";
          const top = y(Math.max(c.open, c.close));
          const bottom = y(Math.min(c.open, c.close));
          const label = payload.timeframe === "1d" ? c.date : `${c.date.slice(5)} ${c.time}`;
          const showLabel = payload.timeframe === "1d"
            ? idx % Math.max(1, Math.ceil(n / 12)) === 0
            : idx === 0 || c.date !== candles[idx - 1]?.date || ["12:00", "15:00"].includes(c.time);
          return <g key={c.timestamp} onMouseEnter={() => setHoverIdx(idx)} className="cursor-crosshair">
            <line x1={cx} y1={y(c.high)} x2={cx} y2={y(c.low)} stroke={color} strokeWidth="1.2" />
            <rect x={cx - bodyW / 2} y={top} width={bodyW} height={Math.max(1.5, bottom - top)} fill={color} />
            {showLabel && <text x={cx} y={H - 12} textAnchor="middle" fill="#94a3b8" fontSize="9">{label}</text>}
          </g>;
        })}
        {stopLoss != null && <g><line x1={padL} y1={y(stopLoss)} x2={W - padR} y2={y(stopLoss)} stroke="#fbbf24" strokeDasharray="5 4" /><text x={padL + 4} y={y(stopLoss) - 4} fill="#fbbf24" fontSize="10">SL</text></g>}
        <line x1={padL} y1={y(trade.entry_price)} x2={W - padR} y2={y(trade.entry_price)} stroke="#34d399" strokeOpacity="0.65" strokeDasharray="3 4" />
        <line x1={padL} y1={y(trade.exit_price)} x2={W - padR} y2={y(trade.exit_price)} stroke="#fb7185" strokeOpacity="0.65" strokeDasharray="3 4" />
        {entryIdx >= 0 && <g><line x1={x(entryIdx)} y1={padT} x2={x(entryIdx)} y2={H - padB} stroke="#34d399" strokeDasharray="4 4" /><text x={x(entryIdx) + 3} y={padT + 11} fill="#34d399" fontSize="10">ENTRY</text></g>}
        {exitIdx >= 0 && <g><line x1={x(exitIdx)} y1={padT} x2={x(exitIdx)} y2={H - padB} stroke="#fb7185" strokeDasharray="4 4" /><text x={x(exitIdx) + 3} y={padT + 23} fill="#fb7185" fontSize="10">EXIT</text></g>}
      </svg>
    </div>
  );
}

function DynamicParamFields({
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
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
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
            <label key={key} className="col-span-2 flex items-center justify-between rounded border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-xs">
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
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
            />
          </label>
        );
      })}
    </div>
  );
}

export default function BacktestStudioPage() {
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [cachedCount, setCachedCount] = useState<number>(0);
  const [cachedCount1d, setCachedCount1d] = useState<number>(0);
  const [tradeMode, setTradeMode] = useState<"intraday" | "swing">("swing");

  // Dynamic Plugin Catalog (Default: Swing 200 EMA Strength + 50 EMA Crossover)
  const [screeners, setScreeners] = useState<ScreenerMeta[]>([]);
  const [strategies, setStrategies] = useState<StrategyMeta[]>([]);
  const [screenerId, setScreenerId] = useState("swing_ema200_strength");
  const [screenerParams, setScreenerParams] = useState<Record<string, number | boolean | string>>({ min_above_ema200_days: 120, max_per_side: 0 });
  const [strategyId, setStrategyId] = useState("swing_ema50_cross");
  const [strategyParams, setStrategyParams] = useState<Record<string, number | boolean | string>>({});
  const [slMethods, setSlMethods] = useState<SlMethodMeta[]>([]);
  const [trailModes, setTrailModes] = useState<SlMethodMeta[]>([]);
  const [slMethod, setSlMethod] = useState("fixed_pct");
  const [slAtrMult, setSlAtrMult] = useState(2.5);
  const [slFixedPct, setSlFixedPct] = useState(4.0);

  // Capital Protection Core
  const [totalCapital, setTotalCapital] = useState(1000000);
  const [riskPct, setRiskPct] = useState(0.5);
  const [maxDailyLossPct, setMaxDailyLossPct] = useState(2.0);
  const [maxTradesPerDay, setMaxTradesPerDay] = useState(3);
  const [maxLeverage, setMaxLeverage] = useState(1.0);
  const [maxOpenPositions, setMaxOpenPositions] = useState(20);
  const [maxHoldDays, setMaxHoldDays] = useState(120);
  const [maxNewTradesPerDay, setMaxNewTradesPerDay] = useState(0);
  const [zeroBrokerage, setZeroBrokerage] = useState(false);
  const [slippagePct, setSlippagePct] = useState(0.015);

  // Universe & Timeline
  const [selectedUniverses, setSelectedUniverses] = useState<UniverseKey[]>(["all"]);
  const [timelinePreset, setTimelinePreset] = useState<"30" | "60" | "250" | "500" | "1250" | "2500" | "10000" | "custom">("1250");
  const [customStartDate, setCustomStartDate] = useState("2025-12-07");
  const [customEndDate, setCustomEndDate] = useState("2026-12-07");

  // Optional Tweaks
  const [trailSlEnabled, setTrailSlEnabled] = useState(false);
  const [trailSlMode, setTrailSlMode] = useState("profit_lock");
  const [trailBreakevenR, setTrailBreakevenR] = useState(0.8);
  const [trailVwapR, setTrailVwapR] = useState(2.0);
  const [chandelierAtrMult, setChandelierAtrMult] = useState(2.5);
  const [profitLockR, setProfitLockR] = useState(0.25);
  const [entryCutoffEnabled, setEntryCutoffEnabled] = useState(false);
  const [entryCutoffTime, setEntryCutoffTime] = useState("11:30");
  const [niftyRegimeEnabled, setNiftyRegimeEnabled] = useState(false);
  const [smallcapRegimeEnabled, setSmallcapRegimeEnabled] = useState(true);
  const [smallcapRegimeIndex, setSmallcapRegimeIndex] = useState<"smallcap250" | "nifty500">("smallcap250");
  const [smallcapRegimeMode, setSmallcapRegimeMode] = useState<"ema_50" | "sma_200" | "ema_200" | "sma_50">("ema_50");
  const [breakoutVolFilterEnabled, setBreakoutVolFilterEnabled] = useState(false);
  const [minBreakoutVolRatio, setMinBreakoutVolRatio] = useState(1.2);
  const [maxOrbRangeEnabled, setMaxOrbRangeEnabled] = useState(false);
  const [maxOrbRangePct, setMaxOrbRangePct] = useState(2.5);
  const [maxConsecLossesEnabled, setMaxConsecLossesEnabled] = useState(false);
  const [maxConsecLosses, setMaxConsecLosses] = useState(2);
  const [pitUniverseEnabled, setPitUniverseEnabled] = useState(false);

  const [hypothesis, setHypothesis] = useState("");
  const [loading, setLoading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressStage, setProgressStage] = useState("");
  const [error, setError] = useState("");
  const [activeVersion, setActiveVersion] = useState<string>("");
  const [breakdowns, setBreakdowns] = useState<Breakdowns | null>(null);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [summary, setSummary] = useState<BacktestSummary | null>(null);
  const [equityCurve, setEquityCurve] = useState<EquityPoint[]>([]);
  const [trades, setTrades] = useState<TradeItem[]>([]);
  const [openTradeChartKey, setOpenTradeChartKey] = useState<string | null>(null);
  const [tradeChartCache, setTradeChartCache] = useState<Record<string, TradeChartPayload>>({});
  const [tradeChartLoadingKey, setTradeChartLoadingKey] = useState<string | null>(null);
  const [tradeChartErrors, setTradeChartErrors] = useState<Record<string, string>>({});

  const modeScreeners = useMemo(
    () => screeners.filter((s) => (s.mode ?? "intraday") === tradeMode),
    [screeners, tradeMode]
  );
  const modeStrategies = useMemo(
    () => strategies.filter((s) => (s.mode ?? "intraday") === tradeMode),
    [strategies, tradeMode]
  );
  const modeSlMethods = useMemo(
    () => slMethods.filter((m) => !m.modes || m.modes.includes(tradeMode)),
    [slMethods, tradeMode]
  );
  const modeTrailModes = useMemo(
    () => trailModes.filter((m) => !m.modes || m.modes.includes(tradeMode)),
    [trailModes, tradeMode]
  );

  const selectedScreener = useMemo(
    () => modeScreeners.find((s) => s.id === screenerId) || null,
    [modeScreeners, screenerId]
  );
  const selectedStrategy = useMemo(
    () => modeStrategies.find((s) => s.id === strategyId) || null,
    [modeStrategies, strategyId]
  );
  const isIntradaySwingStrategy = selectedStrategy?.engine_kind === "intraday_swing";

  async function refreshHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error("API unreachable");
      const data = await res.json();
      setBackendOk(true);
      setCachedCount(data.cached_symbols_5m ?? 0);
      setCachedCount1d(data.cached_symbols_1d ?? 0);
    } catch {
      setBackendOk(false);
    }
  }

  async function loadCatalog() {
    try {
      const res = await fetch(`${API_BASE}/api/catalog`);
      if (!res.ok) return;
      const data = await res.json();
      const scrs: ScreenerMeta[] = data.screeners || [];
      const strats: StrategyMeta[] = data.strategies || [];
      setScreeners(scrs);
      setStrategies(strats);
      setSlMethods(data.sl_methods || []);
      setTrailModes(data.trail_modes || []);

      if (scrs.length > 0) {
        const first = scrs.find((s) => s.id === screenerId) || scrs[0];
        setScreenerId(first.id);
        const defaults: Record<string, number | boolean | string> = {};
        for (const [k, v] of Object.entries(first.params)) defaults[k] = v.default;
        setScreenerParams(defaults);
      }
      if (strats.length > 0) {
        const first = strats.find((s) => s.id === strategyId) || strats[0];
        setStrategyId(first.id);
        const defaults: Record<string, number | boolean | string> = {};
        for (const [k, v] of Object.entries(first.params)) defaults[k] = v.default;
        setStrategyParams(defaults);
      }
    } catch {
      // ignore if API offline
    }
  }

  async function refreshExperiments() {
    try {
      const res = await fetch(`${API_BASE}/api/experiments?limit=15`);
      if (res.ok) {
        const data = await res.json();
        setExperiments(data.experiments || []);
      }
    } catch {
      // ignore if API offline
    }
  }

  useEffect(() => {
    refreshHealth();
    loadCatalog();
    refreshExperiments();
  }, []);

  function handleScreenerSelect(newId: string) {
    setScreenerId(newId);
    const meta = screeners.find((s) => s.id === newId);
    if (meta) {
      const defaults: Record<string, number | boolean | string> = {};
      for (const [k, v] of Object.entries(meta.params)) defaults[k] = v.default;
      setScreenerParams(defaults);
      if (meta.engine_kind === "intraday_swing") {
        const matchingStrategy = strategies.find((s) => s.engine_kind === "intraday_swing");
        if (matchingStrategy && matchingStrategy.id !== strategyId) {
          handleStrategySelect(matchingStrategy.id);
        }
      }
    }
  }

  function handleStrategySelect(newId: string) {
    setStrategyId(newId);
    const meta = strategies.find((s) => s.id === newId);
    if (meta) {
      const defaults: Record<string, number | boolean | string> = {};
      for (const [k, v] of Object.entries(meta.params)) defaults[k] = v.default;
      setStrategyParams(defaults);
      if (meta.engine_kind === "intraday_swing") {
        setSlMethod("strategy_default");
        setTrailSlEnabled(false);
        setNiftyRegimeEnabled(false);
        setSmallcapRegimeEnabled(false);
        setTimelinePreset("60");
      }
    }
  }

  function handleModeToggle(nextMode: "intraday" | "swing") {
    if (nextMode === tradeMode) return;
    setTradeMode(nextMode);

    const matchingScrs = screeners.filter((s) => (s.mode ?? "intraday") === nextMode);
    const matchingStrats = strategies.filter((s) => (s.mode ?? "intraday") === nextMode);
    const matchingSl = slMethods.filter((m) => !m.modes || m.modes.includes(nextMode));
    const matchingTrail = trailModes.filter((m) => !m.modes || m.modes.includes(nextMode));

    if (nextMode === "swing") {
      const scr = matchingScrs.find((s) => s.id === "swing_ema200_strength") || matchingScrs[0];
      const strat = matchingStrats.find((s) => s.id === "swing_ema50_cross") || matchingStrats[0];
      if (scr) handleScreenerSelect(scr.id);
      if (strat) handleStrategySelect(strat.id);
      setSlMethod(matchingSl.find((m) => m.id === "fixed_pct")?.id || matchingSl[0]?.id || "fixed_pct");
      setSlFixedPct(4.0);
      setTrailSlEnabled(false);
      setNiftyRegimeEnabled(false);
      setSmallcapRegimeEnabled(true);
      setSmallcapRegimeIndex("smallcap250");
      setSmallcapRegimeMode("ema_50");
      setMaxLeverage(1.0);
      setMaxOpenPositions(20);
      setMaxHoldDays(120);
      setMaxNewTradesPerDay(0);
      setRiskPct(0.5);
      setSelectedUniverses(["all"]);
      setTimelinePreset("1250");
      setEntryCutoffEnabled(false);
      setBreakoutVolFilterEnabled(false);
    } else {
      const scr = matchingScrs.find((s) => s.id === "base_over_base") || matchingScrs[0];
      const strat = matchingStrats.find((s) => s.id === "base_over_base_vwap") || matchingStrats[0];
      if (scr) handleScreenerSelect(scr.id);
      if (strat) handleStrategySelect(strat.id);
      setSlMethod(matchingSl.find((m) => m.id === "strategy_default")?.id || matchingSl[0]?.id || "strategy_default");
      setSlAtrMult(2.0);
      setTrailSlEnabled(false);
      setTrailSlMode(matchingTrail.find((m) => m.id === "vwap")?.id || "vwap");
      setMaxLeverage(5.0);
      setMaxTradesPerDay(3);
      setRiskPct(0.5);
      setSelectedUniverses(["nifty50"]);
      setTimelinePreset("60");
      setEntryCutoffEnabled(false);
      setBreakoutVolFilterEnabled(false);
      setNiftyRegimeEnabled(false);
      setSmallcapRegimeEnabled(false);
    }
  }

  async function handleFetchYahoo() {
    setLoading(true);
    setError("");
    try {
      const endpoint = tradeMode === "swing"
        ? (isIntradaySwingStrategy ? "/api/data/swing-intraday" : "/api/data/swing-daily")
        : "/api/data/yfinance";
      const res = await fetch(`${API_BASE}${endpoint}`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await refreshHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch Yahoo Finance data");
    } finally {
      setLoading(false);
    }
  }

  async function handleToggleTradeChart(trade: TradeItem, index: number) {
    const key = `${activeVersion}:${index}:${trade.symbol}:${trade.entry_time}`;
    if (openTradeChartKey === key) {
      setOpenTradeChartKey(null);
      return;
    }
    setOpenTradeChartKey(key);
    if (tradeChartCache[key]) return;

    const durationMs = Date.parse(trade.exit_time) - Date.parse(trade.entry_time);
    const timeframe = durationMs > 5 * 24 * 60 * 60 * 1000 ? "1d" : "5m";
    const params = new URLSearchParams({
      symbol: trade.symbol,
      entry_time: trade.entry_time,
      exit_time: trade.exit_time,
      timeframe,
      strategy: trade.strategy,
    });
    if (trade.stop_loss != null) params.set("stop_loss", String(trade.stop_loss));

    setTradeChartLoadingKey(key);
    setTradeChartErrors((prev) => ({ ...prev, [key]: "" }));
    try {
      const res = await fetch(`${API_BASE}/api/candles/trade-chart?${params.toString()}`);
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      const payload: TradeChartPayload = await res.json();
      setTradeChartCache((prev) => ({ ...prev, [key]: payload }));
    } catch (err) {
      setTradeChartErrors((prev) => ({ ...prev, [key]: err instanceof Error ? err.message : "Failed to load trade candles" }));
    } finally {
      setTradeChartLoadingKey(null);
    }
  }

  async function handleRunBacktest() {
    setLoading(true);
    setError("");
    setProgressPct(2);
    setProgressStage(tradeMode === "swing" ? "Starting Swing CNC backtest..." : "Starting backtest...");
    try {
      const startRes = await fetch(`${API_BASE}/api/backtest/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trade_mode: tradeMode,
          screener_id: screenerId,
          screener_params: screenerParams,
          strategy_id: strategyId,
          strategy_params: strategyParams,
          sl_method: slMethod,
          sl_atr_mult: slAtrMult,
          sl_fixed_pct: slFixedPct,
          total_capital: totalCapital,
          risk_per_trade_pct: riskPct / 100,
          max_daily_loss_pct: maxDailyLossPct / 100,
          max_trades_per_day: maxTradesPerDay,
          max_leverage: tradeMode === "swing" ? 1.0 : maxLeverage,
          max_open_positions: maxOpenPositions,
          max_hold_days: maxHoldDays,
          max_new_trades_per_day: maxNewTradesPerDay,
          allow_short_swing: false,
          zero_brokerage: tradeMode === "swing" ? true : zeroBrokerage,
          slippage_pct: slippagePct / 100,
          trail_sl_enabled: trailSlEnabled,
          trail_sl_mode: trailSlMode,
          trail_breakeven_r: trailBreakevenR,
          trail_vwap_r: trailVwapR,
          chandelier_atr_mult: chandelierAtrMult,
          profit_lock_r: profitLockR,
          entry_cutoff_enabled: tradeMode === "swing" ? false : entryCutoffEnabled,
          entry_cutoff_time: entryCutoffTime,
          nifty_regime_enabled: niftyRegimeEnabled,
          nifty_regime_mode: "sma_200",
          smallcap_regime_enabled: tradeMode === "swing" ? smallcapRegimeEnabled : false,
          smallcap_regime_index: smallcapRegimeIndex,
          smallcap_regime_mode: smallcapRegimeMode,
          breakout_vol_filter_enabled: breakoutVolFilterEnabled,
          min_breakout_vol_ratio: minBreakoutVolRatio,
          max_orb_range_enabled: maxOrbRangeEnabled,
          max_orb_range_pct: maxOrbRangePct,
          max_consecutive_losses_enabled: maxConsecLossesEnabled,
          max_consecutive_losses: maxConsecLosses,
          pit_universe_enabled: pitUniverseEnabled,
          universe_names: selectedUniverses,
          universe_name: null,
          universe_limit: null,
          lookback_days: timelinePreset === "custom" ? 1250 : Number(timelinePreset),
          start_date: timelinePreset === "custom" ? customStartDate : null,
          end_date: timelinePreset === "custom" ? customEndDate : null,
          timeframe: tradeMode === "swing" ? "1d" : "5m",
          use_sample_if_empty: true,
          hypothesis,
        }),
      });
      if (!startRes.ok) throw new Error(`HTTP ${startRes.status}`);
      const { job_id } = await startRes.json();

      while (true) {
        await new Promise((r) => setTimeout(r, 300));
        const statusRes = await fetch(`${API_BASE}/api/backtest/status/${job_id}`);
        if (!statusRes.ok) throw new Error(`Status HTTP ${statusRes.status}`);
        const job = await statusRes.json();
        setProgressPct(job.progress_pct ?? 0);
        setProgressStage(job.stage ?? "Running...");

        if (job.status === "done" && job.result) {
          setActiveVersion(job.result.version || "");
          setBreakdowns(job.result.breakdowns || null);
          setSummary(job.result.summary);
          setEquityCurve(job.result.equity_curve || []);
          setTrades(job.result.trades || []);
          await refreshHealth();
          await refreshExperiments();
          break;
        }
        if (job.status === "error") {
          throw new Error(job.error || "Backtest failed");
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Backtest failed");
    } finally {
      setLoading(false);
    }
  }

  const riskInr = Math.round(totalCapital * (riskPct / 100));
  const dailyMaxInr = Math.round(totalCapital * (maxDailyLossPct / 100));

  return (
    <main className="mx-auto max-w-7xl px-6 py-8">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="text-2xl font-bold tracking-tight text-white">
              AlgoIdeation — Modular NSE Backtest Studio
            </h1>
            <nav className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
              <span className="rounded-md bg-emerald-600/30 px-3 py-1 font-semibold text-emerald-300">
                Backtest Studio
              </span>
              <Link href="/screener" className="rounded-md px-3 py-1 text-slate-400 hover:text-white transition">
                Screener
              </Link>
            </nav>
          </div>
          <p className="text-sm text-slate-400">
            {tradeMode === "swing"
              ? isIntradaySwingStrategy
                ? `Swing CNC (5m Entry/Exit, Overnight Hold) • Max Risk: INR ${riskInr}/trade`
                : maxOpenPositions > 0
                  ? `Swing CNC (1D Long-Only) • Max ${maxOpenPositions} Live • Slot: INR ${Math.round(totalCapital / maxOpenPositions).toLocaleString()}/trade • Max Risk: INR ${riskInr}/trade`
                  : `Swing CNC (1D Long-Only) • Unlimited Live Trades • Max Risk: INR ${riskInr}/trade`
              : `Intraday MIS (5m) • Plug-and-Play Screeners & Strategies • Risk: INR ${riskInr}/trade • Daily Cap: INR ${dailyMaxInr}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
            <button
              type="button"
              onClick={() => handleModeToggle("intraday")}
              className={`rounded-md px-3 py-1 font-semibold transition ${
                tradeMode === "intraday"
                  ? "bg-emerald-600/30 text-emerald-300"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Intraday (5m MIS)
            </button>
            <button
              type="button"
              onClick={() => handleModeToggle("swing")}
              className={`rounded-md px-3 py-1 font-semibold transition ${
                tradeMode === "swing"
                  ? "bg-sky-600/30 text-sky-300"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Swing (CNC)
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
            {backendOk === true
              ? tradeMode === "swing"
                ? `API Connected (${isIntradaySwingStrategy ? `${cachedCount} 5m` : cachedCount1d > 0 ? `${cachedCount1d} 1D` : `${cachedCount} 5m→1D`})`
                : `API Connected (${cachedCount} 5m cached)`
              : backendOk === false
              ? "API Disconnected (Start scripts/run_api.py)"
              : "Checking API..."}
          </span>
          <button
            onClick={handleFetchYahoo}
            disabled={loading}
            className="rounded-md border border-emerald-700/60 bg-emerald-950/60 px-3 py-1.5 text-emerald-300 hover:bg-emerald-900/60 disabled:opacity-50"
          >
            {tradeMode === "swing"
              ? isIntradaySwingStrategy
                ? "Sync Swing 5m (60d Yahoo)"
                : "Sync Daily (Max Yahoo)"
              : "Sync NSE 750 (60d Yahoo)"}
          </button>
        </div>
      </header>

      {error && (
        <div className="mb-4 rounded-md border border-rose-700/50 bg-rose-950/50 px-4 py-2 text-sm text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-4">
        {/* Left: Modular Controls */}
        <section className="space-y-4 lg:col-span-1">
          {/* 1. Screener Plugin */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-3 text-sm">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                1. Screener Strategy
              </h2>
              {selectedScreener && (
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                  {selectedScreener.schedule.frequency === "once_daily"
                    ? `@ ${selectedScreener.schedule.run_time} daily`
                    : `Every ${selectedScreener.schedule.interval_minutes}m (${selectedScreener.schedule.run_time}–${selectedScreener.schedule.end_time})`}
                </span>
              )}
            </div>
            <select
              value={screenerId}
              onChange={(e) => handleScreenerSelect(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-white"
            >
              {modeScreeners.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
            {selectedScreener && (
              <>
                <p className="text-[11px] text-slate-400">{selectedScreener.description}</p>
                <DynamicParamFields
                  schema={selectedScreener.params}
                  values={screenerParams}
                  onChange={(k, v) => setScreenerParams((prev) => ({ ...prev, [k]: v }))}
                />
              </>
            )}
          </div>

          {/* 2. Execution Strategy Plugin */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-3 text-sm">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-sky-400">
              2. Execution Strategy
            </h2>
            <select
              value={strategyId}
              onChange={(e) => handleStrategySelect(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-white"
            >
              {modeStrategies.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
            {selectedStrategy && (
              <>
                <p className="text-[11px] text-slate-400">{selectedStrategy.description}</p>
                <DynamicParamFields
                  schema={selectedStrategy.params}
                  values={strategyParams}
                  onChange={(k, v) => setStrategyParams((prev) => ({ ...prev, [k]: v }))}
                />
              </>
            )}
            {!isIntradaySwingStrategy && selectedStrategy?.supports_sl_method !== false && <div className="border-t border-slate-800 pt-2">
              <span className="text-xs text-slate-400">Stop-Loss Strategy</span>
              <select
                value={slMethod}
                onChange={(e) => setSlMethod(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-white"
              >
                {modeSlMethods.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
              {slMethods.find((m) => m.id === slMethod)?.description && (
                <p className="mt-1 text-[11px] text-slate-400">
                  {slMethods.find((m) => m.id === slMethod)?.description}
                </p>
              )}
              {slMethod === "atr_multiple" && (
                <label className="mt-2 block">
                  <span className="text-xs text-slate-400">ATR Multiplier</span>
                  <input
                    type="number"
                    step="0.25"
                    min={0.5}
                    max={6}
                    value={slAtrMult}
                    onChange={(e) => setSlAtrMult(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                  />
                </label>
              )}
              {slMethod === "fixed_pct" && (
                <label className="mt-2 block">
                  <span className="text-xs text-slate-400">Fixed SL (%)</span>
                  <input
                    type="number"
                    step="0.5"
                    min={0.5}
                    max={50}
                    value={slFixedPct}
                    onChange={(e) => setSlFixedPct(Number(e.target.value))}
                    className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                  />
                </label>
              )}
            </div>}
          </div>

          {/* 3. Universe, Timeline & Risk Core */}
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-3 text-xs">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              3. Universe & Risk Core
            </h2>
            <div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Stock Universe (NSE Indices)</span>
                <span className="text-[11px] text-emerald-400">
                  {describeUniverseSelection(selectedUniverses)}
                </span>
              </div>
              <div className="mt-1 grid grid-cols-2 gap-1.5">
                {UNIVERSE_OPTIONS.map((opt) => {
                  const isActive = selectedUniverses.includes(opt.key);
                  return (
                    <button
                      key={opt.key}
                      type="button"
                      onClick={() => setSelectedUniverses((prev) => toggleUniverseSelection(prev, opt.key))}
                      className={`rounded border px-2 py-1 font-medium transition ${
                        isActive
                          ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                          : "border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => setSelectedUniverses(["all"])}
                  className={`col-span-2 rounded border px-2 py-1 font-medium transition ${
                    selectedUniverses.includes("all")
                      ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                      : "border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  All (750)
                </button>
              </div>
            </div>

            <div>
              <span className="text-slate-400">Backtest Timeline (Trading Days)</span>
              <div className={`mt-1 grid gap-1.5 ${tradeMode === "swing" ? "grid-cols-2" : "grid-cols-3"}`}>
                {(tradeMode === "swing"
                  ? [
                      { label: "1Y (250d)", value: "250" as const },
                      { label: "2Y (500d)", value: "500" as const },
                      { label: "5Y (1250d)", value: "1250" as const },
                      { label: "10Y (2500d)", value: "2500" as const },
                      { label: "Max (2007+)", value: "10000" as const },
                      { label: "Custom", value: "custom" as const },
                    ]
                  : [
                      { label: "30 Days", value: "30" as const },
                      { label: "60 Days", value: "60" as const },
                      { label: "1Y (250d)", value: "250" as const },
                      { label: "2Y (500d)", value: "500" as const },
                      { label: "5Y (1250d)", value: "1250" as const },
                      { label: "Custom", value: "custom" as const },
                    ]
                ).map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setTimelinePreset(opt.value)}
                    className={`rounded border px-2 py-1 font-medium transition ${
                      timelinePreset === opt.value
                        ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                        : "border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              {timelinePreset === "custom" && (
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <label className="block">
                    <span className="text-[11px] text-slate-400">Start Date</span>
                    <input
                      type="date"
                      value={customStartDate}
                      max={customEndDate || undefined}
                      onChange={(e) => setCustomStartDate(e.target.value)}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white [color-scheme:dark]"
                    />
                  </label>
                  <label className="block">
                    <span className="text-[11px] text-slate-400">End Date</span>
                    <input
                      type="date"
                      value={customEndDate}
                      min={customStartDate || undefined}
                      onChange={(e) => setCustomEndDate(e.target.value)}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white [color-scheme:dark]"
                    />
                  </label>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="text-slate-400">Capital (INR)</span>
                <input
                  type="number"
                  value={totalCapital}
                  onChange={(e) => setTotalCapital(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                />
              </label>
              <label className="block">
                <span className="text-slate-400">Risk / Trade (%)</span>
                <input
                  type="number"
                  step="0.1"
                  value={riskPct}
                  onChange={(e) => setRiskPct(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                />
              </label>
              {tradeMode === "swing" ? (
                <>
                  <label className="block">
                    <span className="text-slate-400">Max Live Trades (0=No Cap)</span>
                    <input
                      type="number"
                      min={0}
                      value={maxOpenPositions}
                      onChange={(e) => setMaxOpenPositions(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                  <label className="block">
                    <span className="text-slate-400">Max Hold Days (0=Off)</span>
                    <input
                      type="number"
                      min={0}
                      max={365}
                      value={maxHoldDays}
                      onChange={(e) => setMaxHoldDays(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                  <label className="block">
                    <span className="text-slate-400">Max New/Day (0=Off)</span>
                    <input
                      type="number"
                      min={0}
                      max={50}
                      value={maxNewTradesPerDay}
                      onChange={(e) => setMaxNewTradesPerDay(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                </>
              ) : (
                <>
                  <label className="block">
                    <span className="text-slate-400">Max Daily Loss (%)</span>
                    <input
                      type="number"
                      step="0.5"
                      value={maxDailyLossPct}
                      onChange={(e) => setMaxDailyLossPct(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                  <label className="block">
                    <span className="text-slate-400">Max Trades/Day</span>
                    <input
                      type="number"
                      value={maxTradesPerDay}
                      onChange={(e) => setMaxTradesPerDay(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                  <label className="block">
                    <span className="text-slate-400">Max Leverage (x)</span>
                    <input
                      type="number"
                      step="0.5"
                      min={1}
                      max={5}
                      value={maxLeverage}
                      onChange={(e) => setMaxLeverage(Number(e.target.value))}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                    />
                  </label>
                </>
              )}
              <label className="block">
                <span className="text-slate-400">Slippage / Leg (%)</span>
                <input
                  type="number"
                  step="0.01"
                  value={slippagePct}
                  onChange={(e) => setSlippagePct(Number(e.target.value))}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                />
              </label>
            </div>

            {tradeMode === "swing" ? (
              <div className="rounded border border-sky-800/60 bg-sky-950/30 px-2.5 py-2 text-[11px] text-sky-300">
                Long-Only CNC Delivery (1.0x Cash) • 0.1% STT both sides + ₹21.83 DP fee
              </div>
            ) : (
              <div>
                <span className="text-slate-400">Brokerage Model</span>
                <div className="mt-1 grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => setZeroBrokerage(false)}
                    className={`rounded border px-2 py-1 font-medium ${
                      !zeroBrokerage
                        ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                        : "border-slate-700 bg-slate-950 text-slate-300"
                    }`}
                  >
                    FYERS (₹20)
                  </button>
                  <button
                    type="button"
                    onClick={() => setZeroBrokerage(true)}
                    className={`rounded border px-2 py-1 font-medium ${
                      zeroBrokerage
                        ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                        : "border-slate-700 bg-slate-950 text-slate-300"
                    }`}
                  >
                    Zero (₹0)
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* 4. Optional Tweaks (All OFF by Default) */}
          {!isIntradaySwingStrategy && <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-2.5 text-xs">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-amber-400">
              4. Optional Tweaks (OFF by Default)
            </h2>

            {/* Trailing SL */}
            <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
              <div className="flex items-center justify-between">
                <span className="text-slate-300">Trailing Stop-Loss</span>
                <button
                  type="button"
                  onClick={() => setTrailSlEnabled(!trailSlEnabled)}
                  className={`rounded px-2 py-0.5 font-medium ${
                    trailSlEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {trailSlEnabled ? "ON" : "OFF"}
                </button>
              </div>
              {trailSlEnabled && (
                <div className="mt-2 space-y-2">
                  <label className="block">
                    <span className="text-[11px] text-slate-400">Trail Mode</span>
                    <select
                      value={trailSlMode}
                      onChange={(e) => setTrailSlMode(e.target.value)}
                      className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                    >
                      {modeTrailModes.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <label className="block">
                      <span className="text-[11px] text-slate-400">
                        {trailSlMode === "profit_lock" ? "Lock Trigger @ R" : "Breakeven @ R"}
                      </span>
                      <input
                        type="number"
                        step="0.05"
                        value={trailBreakevenR}
                        onChange={(e) => setTrailBreakevenR(Number(e.target.value))}
                        className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                      />
                    </label>
                    {trailSlMode === "profit_lock" ? (
                      <label className="block">
                        <span className="text-[11px] text-slate-400">Profit Lock Floor (R)</span>
                        <input
                          type="number"
                          step="0.05"
                          value={profitLockR}
                          onChange={(e) => setProfitLockR(Number(e.target.value))}
                          className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                        />
                      </label>
                    ) : (
                      <label className="block">
                        <span className="text-[11px] text-slate-400">Trail Start @ R</span>
                        <input
                          type="number"
                          step="0.1"
                          value={trailVwapR}
                          onChange={(e) => setTrailVwapR(Number(e.target.value))}
                          className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                        />
                      </label>
                    )}
                  </div>
                  {trailSlMode === "chandelier_atr" && (
                    <label className="block">
                      <span className="text-[11px] text-slate-400">Chandelier ATR Mult</span>
                      <input
                        type="number"
                        step="0.25"
                        value={chandelierAtrMult}
                        onChange={(e) => setChandelierAtrMult(Number(e.target.value))}
                        className="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                      />
                    </label>
                  )}
                </div>
              )}
            </div>

            {/* Entry Cutoff (Intraday only) */}
            {tradeMode === "intraday" && (
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
                <div className="flex items-center justify-between">
                  <span className="text-slate-300">Entry Cutoff Time</span>
                  <button
                    type="button"
                    onClick={() => setEntryCutoffEnabled(!entryCutoffEnabled)}
                    className={`rounded px-2 py-0.5 font-medium ${
                      entryCutoffEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {entryCutoffEnabled ? "ON" : "OFF"}
                  </button>
                </div>
                {entryCutoffEnabled && (
                  <div className="mt-2 grid grid-cols-3 gap-1">
                    {["11:30", "12:30", "13:30"].map((t) => (
                      <button
                        key={t}
                        type="button"
                        onClick={() => setEntryCutoffTime(t)}
                        className={`rounded border py-1 ${
                          entryCutoffTime === t
                            ? "border-emerald-500 bg-emerald-600/25 text-emerald-300"
                            : "border-slate-700 bg-slate-950 text-slate-300"
                        }`}
                      >
                        {t}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Breakout Volume Filter */}
            <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
              <div className="flex items-center justify-between">
                <span className="text-slate-300">Breakout Vol Surge</span>
                <button
                  type="button"
                  onClick={() => setBreakoutVolFilterEnabled(!breakoutVolFilterEnabled)}
                  className={`rounded px-2 py-0.5 font-medium ${
                    breakoutVolFilterEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {breakoutVolFilterEnabled ? "ON" : "OFF"}
                </button>
              </div>
              {breakoutVolFilterEnabled && (
                <input
                  type="number"
                  step="0.1"
                  value={minBreakoutVolRatio}
                  onChange={(e) => setMinBreakoutVolRatio(Number(e.target.value))}
                  className="mt-2 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                />
              )}
            </div>

            {/* Max ORB Range (Intraday only) */}
            {tradeMode === "intraday" && (
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
                <div className="flex items-center justify-between">
                  <span className="text-slate-300">Max ORB Range (%)</span>
                  <button
                    type="button"
                    onClick={() => setMaxOrbRangeEnabled(!maxOrbRangeEnabled)}
                    className={`rounded px-2 py-0.5 font-medium ${
                      maxOrbRangeEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {maxOrbRangeEnabled ? "ON" : "OFF"}
                  </button>
                </div>
                {maxOrbRangeEnabled && (
                  <input
                    type="number"
                    step="0.5"
                    value={maxOrbRangePct}
                    onChange={(e) => setMaxOrbRangePct(Number(e.target.value))}
                    className="mt-2 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                  />
                )}
              </div>
            )}

            {/* Smallcap 250 / Broad Regime Filter (Swing default ON: Smallcap 250 > 50 EMA) */}
            {tradeMode === "swing" && (
              <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-slate-300">Smallcap 250 Regime Filter</span>
                    <div className="text-[10px] text-slate-500">Nifty Smallcap 250 (2005+) &gt; 50 EMA default</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSmallcapRegimeEnabled(!smallcapRegimeEnabled)}
                    className={`rounded px-2 py-0.5 font-medium ${
                      smallcapRegimeEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {smallcapRegimeEnabled ? "ON" : "OFF"}
                  </button>
                </div>
                {smallcapRegimeEnabled && (
                  <div className="mt-2 grid grid-cols-2 gap-1.5">
                    <select
                      value={smallcapRegimeIndex}
                      onChange={(e) => setSmallcapRegimeIndex(e.target.value as "smallcap250" | "nifty500")}
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
                    >
                      <option value="smallcap250">Nifty Smallcap 250</option>
                      <option value="nifty500">Nifty 500</option>
                    </select>
                    <select
                      value={smallcapRegimeMode}
                      onChange={(e) =>
                        setSmallcapRegimeMode(e.target.value as "ema_50" | "sma_200" | "ema_200" | "sma_50")
                      }
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
                    >
                      <option value="ema_50">Close &ge; 50 EMA</option>
                      <option value="sma_200">Close &ge; 200 SMA</option>
                      <option value="ema_200">Close &ge; 200 EMA</option>
                      <option value="sma_50">Close &ge; 50 SMA</option>
                    </select>
                  </div>
                )}
              </div>
            )}

            {/* Nifty 50 Regime Filter (Swing: Close >= 200 SMA, OFF by default) */}
            <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/60 p-2">
              <div>
                <span className="text-slate-300">
                  {tradeMode === "swing" ? "Nifty 50 > 200 SMA Filter" : "Nifty 50 Regime Filter"}
                </span>
                {tradeMode === "swing" && (
                  <div className="text-[10px] text-slate-500">Large-cap trend gate (OFF by default)</div>
                )}
              </div>
              <button
                type="button"
                onClick={() => setNiftyRegimeEnabled(!niftyRegimeEnabled)}
                className={`rounded px-2 py-0.5 font-medium ${
                  niftyRegimeEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                }`}
              >
                {niftyRegimeEnabled ? "ON" : "OFF"}
              </button>
            </div>

            {tradeMode === "swing" && (
              <div className="flex items-center justify-between rounded border border-slate-800 bg-slate-950/60 p-2">
                <div>
                  <span className="text-slate-300">Point-in-Time Universe</span>
                  <div className="text-[10px] text-slate-500">Semi-annual cap rank + delisted exits</div>
                </div>
                <button
                  type="button"
                  onClick={() => setPitUniverseEnabled(!pitUniverseEnabled)}
                  className={`rounded px-2 py-0.5 font-medium ${
                    pitUniverseEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {pitUniverseEnabled ? "ON" : "OFF"}
                </button>
              </div>
            )}

            <div className="rounded border border-slate-800 bg-slate-950/60 p-2">
              <div className="flex items-center justify-between">
                <span className="text-slate-300">Consecutive Loss Stop</span>
                <button
                  type="button"
                  onClick={() => setMaxConsecLossesEnabled(!maxConsecLossesEnabled)}
                  className={`rounded px-2 py-0.5 font-medium ${
                    maxConsecLossesEnabled ? "bg-emerald-600/30 text-emerald-300" : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {maxConsecLossesEnabled ? "ON" : "OFF"}
                </button>
              </div>
              {maxConsecLossesEnabled && (
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={maxConsecLosses}
                  onChange={(e) => setMaxConsecLosses(Number(e.target.value))}
                  className="mt-2 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-white"
                />
              )}
            </div>

          </div>}

          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <label className="block text-xs">
              <span className="text-slate-400">Experiment Hypothesis (Note)</span>
              <input
                type="text"
                value={hypothesis}
                onChange={(e) => setHypothesis(e.target.value)}
                placeholder="e.g. Pure baseline ORB+VWAP"
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
              />
            </label>
            <button
              onClick={handleRunBacktest}
              disabled={loading}
              className="w-full rounded-md bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {loading ? "Running..." : "Run Backtest"}
            </button>
          </div>
        </section>

        {/* Right: Results */}
        <section className="space-y-6 lg:col-span-3">
          {loading && progressStage && (
            <div className="rounded-lg border border-emerald-800/60 bg-slate-900/80 p-4">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-medium text-emerald-300">{progressStage}</span>
                <span className="font-semibold text-white">{progressPct}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-emerald-500 transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </div>
          )}

          {summary && (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Net P&L</div>
                <div
                  className={`text-lg font-bold ${
                    summary.net_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  INR {summary.net_pnl.toLocaleString("en-IN")}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Gross P&L</div>
                <div className="text-lg font-bold text-slate-200">
                  INR {summary.gross_pnl.toLocaleString("en-IN")}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Total Charges</div>
                <div className="text-lg font-bold text-slate-300">
                  INR {summary.total_charges.toLocaleString("en-IN")}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Win Rate / PF</div>
                <div className="text-lg font-bold text-white">
                  {summary.win_rate_pct}% / {summary.profit_factor}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Trades (Avg/Day)</div>
                <div className="text-lg font-bold text-white">
                  {summary.total_trades} ({summary.avg_trades_per_day})
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Max Drawdown</div>
                <div className="text-lg font-bold text-amber-400">{summary.max_drawdown_pct}%</div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">Annualized Return (CAGR)</div>
                <div
                  className={`text-lg font-bold ${
                    (summary.annualized_return_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {summary.annualized_return_pct ?? 0}%
                </div>
                {summary.nifty_annualized_pct != null && (
                  <div className="text-[11px] text-sky-400">Nifty 50: {summary.nifty_annualized_pct}%/yr</div>
                )}
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-xs text-slate-400">XIRR (Trade Cashflows)</div>
                <div
                  className={`text-lg font-bold ${
                    (summary.xirr_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {summary.xirr_pct ?? 0}%
                </div>
              </div>
            </div>
          )}

          <EquityChart data={equityCurve} initialCapital={totalCapital} niftyReturnPct={summary?.nifty_return_pct} />

          {breakdowns && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                <div className="mb-2 flex items-center justify-between text-xs">
                  <span className="font-semibold uppercase tracking-wider text-slate-300">
                    Exit Attribution {activeVersion && `(${activeVersion})`}
                  </span>
                  <span className="text-slate-400">
                    Avg MFE: <b className="text-emerald-400">{breakdowns.avg_mfe_r}R</b> • Avg MAE:{" "}
                    <b className="text-rose-400">{breakdowns.avg_mae_r}R</b>
                  </span>
                </div>
                <div className="space-y-1.5 text-xs">
                  {Object.entries(breakdowns.by_exit_reason).map(([reason, b]) => (
                    <div key={reason} className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1.5">
                      <span className="font-medium text-slate-200">{reason} ({b.trades})</span>
                      <span className="text-slate-400">
                        Gross {b.gross_pnl.toFixed(0)} | Chg {b.charges.toFixed(0)} |{" "}
                        <b className={b.net_pnl >= 0 ? "text-emerald-400" : "text-rose-400"}>
                          Net {b.net_pnl.toFixed(0)}
                        </b>
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Strategy & Side Attribution
                </div>
                <div className="space-y-1.5 text-xs">
                  {Object.entries(breakdowns.by_strategy_direction).map(([key, b]) => (
                    <div key={key} className="flex items-center justify-between rounded bg-slate-950/60 px-2.5 py-1.5">
                      <span className="font-medium text-slate-200">
                        {key} ({b.trades} • {b.win_rate_pct}%)
                      </span>
                      <span className={b.net_pnl >= 0 ? "font-semibold text-emerald-400" : "font-semibold text-rose-400"}>
                        INR {b.net_pnl.toFixed(0)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/60">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
                <tr>
                  <th className="px-3 py-2">Date</th>
                  <th className="px-3 py-2">Symbol</th>
                  <th className="px-3 py-2">Side</th>
                  <th className="px-3 py-2">Strategy</th>
                  <th className="px-3 py-2">Qty</th>
                  <th className="px-3 py-2">Entry</th>
                  <th className="px-3 py-2">Exit</th>
                  <th className="px-3 py-2">MFE / MAE</th>
                  <th className="px-3 py-2">Reason</th>
                  <th className="px-3 py-2">Charges</th>
                  <th className="px-3 py-2 text-right">Net P&L</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {trades.length === 0 ? (
                  <tr>
                    <td colSpan={11} className="px-3 py-6 text-center text-slate-500">
                      No trades yet. Pick a Screener & Strategy and click &quot;Run Backtest&quot;.
                    </td>
                  </tr>
                ) : (
                  trades.map((t, i) => {
                    const chartKey = `${activeVersion}:${i}:${t.symbol}:${t.entry_time}`;
                    const chartOpen = openTradeChartKey === chartKey;
                    return (
                    <Fragment key={chartKey}>
                    <tr className="hover:bg-slate-800/40">
                      <td className="px-3 py-2 text-slate-300">
                        <div className="flex min-w-[96px] flex-col items-start gap-1">
                          <span>{t.date}</span>
                          <button
                            type="button"
                            onClick={() => void handleToggleTradeChart(t, i)}
                            aria-expanded={chartOpen}
                            className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px] text-sky-300 hover:border-sky-500"
                          >
                            {chartOpen ? "Hide chart ▲" : "Chart ▼"}
                          </button>
                        </div>
                      </td>
                      <td className="px-3 py-2 font-medium text-white">{t.symbol}</td>
                      <td className="px-3 py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 font-semibold ${
                            t.direction === "LONG"
                              ? "bg-emerald-500/15 text-emerald-400"
                              : "bg-rose-500/15 text-rose-400"
                          }`}
                        >
                          {t.direction}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-slate-300">{t.strategy}</td>
                      <td className="px-3 py-2 text-slate-300">{t.quantity}</td>
                      <td className="px-3 py-2 text-slate-300">{t.entry_price.toFixed(2)}</td>
                      <td className="px-3 py-2 text-slate-300">{t.exit_price.toFixed(2)}</td>
                      <td className="px-3 py-2 text-slate-400">
                        {t.mfe_r ?? 0}R / {t.mae_r ?? 0}R
                      </td>
                      <td className="px-3 py-2 text-slate-400">
                        {t.exit_reason}
                        {tradeMode === "swing" && t.bars_held
                          ? t.strategy === "swing_morning_top_gainer_hold"
                            ? ` (${t.bars_held} 5m bars)`
                            : ` (${t.bars_held}d)`
                          : ""}
                      </td>
                      <td className="px-3 py-2 text-slate-400">{t.charges.toFixed(2)}</td>
                      <td
                        className={`px-3 py-2 text-right font-semibold ${
                          t.net_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {t.net_pnl.toFixed(2)}
                      </td>
                    </tr>
                    {chartOpen && (
                      <tr className="bg-slate-950/40">
                        <td colSpan={11} className="p-3">
                          <TradeChartPanel
                            trade={t}
                            payload={tradeChartCache[chartKey]}
                            loading={tradeChartLoadingKey === chartKey}
                            error={tradeChartErrors[chartKey]}
                          />
                        </td>
                      </tr>
                    )}
                    </Fragment>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {experiments.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                Versioned Experiment Log (data_store/experiments/)
              </h3>
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Ver</th>
                    <th className="py-1.5 pr-3">Screener → Strategy</th>
                    <th className="py-1.5 pr-3">Universe / Days</th>
                    <th className="py-1.5 pr-3">Hypothesis</th>
                    <th className="py-1.5 pr-3">Trades</th>
                    <th className="py-1.5 pr-3">Win % / PF</th>
                    <th className="py-1.5 pr-3">Charges</th>
                    <th className="py-1.5 pr-3">Max DD</th>
                    <th className="py-1.5 text-right">Net P&L</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {experiments.map((exp) => (
                    <tr key={exp.version} className="hover:bg-slate-800/30">
                      <td className="py-1.5 pr-3 font-mono font-semibold text-emerald-300">{exp.version}</td>
                      <td className="py-1.5 pr-3 text-slate-300">
                        {String(exp.params.screener_id ?? "-")} → {String(exp.params.strategy_id ?? "-")}
                      </td>
                      <td className="py-1.5 pr-3 text-slate-300">
                        {exp.params.universe_name
                          ? String(exp.params.universe_name)
                          : `Top ${String(exp.params.universe_limit ?? "All")}`}{" "}
                        • {String(exp.params.lookback_days ?? "All")}d
                      </td>
                      <td className="py-1.5 pr-3 text-slate-400">{exp.hypothesis || "-"}</td>
                      <td className="py-1.5 pr-3 text-slate-300">{exp.summary.total_trades}</td>
                      <td className="py-1.5 pr-3 text-slate-300">
                        {exp.summary.win_rate_pct}% / {exp.summary.profit_factor}
                      </td>
                      <td className="py-1.5 pr-3 text-slate-400">INR {exp.summary.total_charges.toFixed(0)}</td>
                      <td className="py-1.5 pr-3 text-amber-400">{exp.summary.max_drawdown_pct}%</td>
                      <td
                        className={`py-1.5 text-right font-semibold ${
                          exp.summary.net_pnl >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        INR {exp.summary.net_pnl.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
