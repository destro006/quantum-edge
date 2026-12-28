/**
 * Strict finite numeric guards & safe formatters.
 * Prevents `null !== undefined` crashes when calling `.toFixed()` or `.toLocaleString()`
 * on nullable backend fields (`spread_pips`, `price`, `bid`, `ask`, `profit_factor`, etc.).
 */

export function isFiniteNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

export function fmtFixed(v: unknown, dec = 2, fallback = "—"): string {
  if (!isFiniteNum(v)) return fallback;
  const safeDec = Number.isInteger(dec) && dec >= 0 && dec <= 12 ? dec : 2;
  return v.toFixed(safeDec);
}

export function fmtLocaleUsd(
  v: unknown,
  fallback = "0.00",
  minFrac = 2,
  maxFrac = 2,
): string {
  if (!isFiniteNum(v)) return fallback;
  return v.toLocaleString("en-US", {
    minimumFractionDigits: minFrac,
    maximumFractionDigits: maxFrac,
  });
}
