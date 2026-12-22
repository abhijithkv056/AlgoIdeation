export type UniverseKey =
  | "nifty50"
  | "nifty100"
  | "nifty250"
  | "midcap150"
  | "smallcap250"
  | "microcap250"
  | "all";

export const UNIVERSE_OPTIONS: { key: Exclude<UniverseKey, "all">; label: string }[] = [
  { key: "nifty50", label: "Nifty 50" },
  { key: "nifty100", label: "Nifty 100" },
  { key: "nifty250", label: "Nifty 250" },
  { key: "midcap150", label: "Midcap 150" },
  { key: "smallcap250", label: "Smallcap 250" },
  { key: "microcap250", label: "Microcap 250" },
];

const RANGE_MAP: Record<Exclude<UniverseKey, "all">, [number, number]> = {
  nifty50: [0, 50],
  nifty100: [0, 100],
  nifty250: [0, 250],
  midcap150: [100, 250],
  smallcap250: [250, 500],
  microcap250: [500, 750],
};

function coversAll750(keys: UniverseKey[]): boolean {
  const has = (k: UniverseKey) => keys.includes(k);
  if (UNIVERSE_OPTIONS.every((o) => has(o.key))) return true;
  const coversTop250 = has("nifty250") || (has("nifty100") && has("midcap150"));
  return coversTop250 && has("smallcap250") && has("microcap250");
}

export function toggleUniverseSelection(current: UniverseKey[], clicked: UniverseKey): UniverseKey[] {
  if (clicked === "all") return ["all"];
  const base = current.filter((k): k is Exclude<UniverseKey, "all"> => k !== "all");
  const next = base.includes(clicked) ? base.filter((k) => k !== clicked) : [...base, clicked];
  if (next.length === 0 || coversAll750(next)) return ["all"];
  const order = UNIVERSE_OPTIONS.map((o) => o.key);
  return next.sort((a, b) => order.indexOf(a) - order.indexOf(b));
}

export function estimateUniqueUniverseCount(selected: UniverseKey[]): number {
  if (selected.includes("all")) return 750;
  const covered = new Set<number>();
  for (const k of selected) {
    if (k === "all") return 750;
    const [start, end] = RANGE_MAP[k];
    for (let i = start; i < end; i++) covered.add(i);
  }
  return covered.size;
}

export function describeUniverseSelection(selected: UniverseKey[]): string {
  if (selected.includes("all")) return "All (750)";
  const labels = UNIVERSE_OPTIONS.filter((o) => selected.includes(o.key)).map((o) => o.label);
  const count = estimateUniqueUniverseCount(selected);
  return `${labels.join(" + ")} (${count} unique stocks)`;
}
