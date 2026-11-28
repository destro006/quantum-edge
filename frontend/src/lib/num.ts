import React, { useEffect, useState } from "react";

/**
 * Normalize a raw decimal draft string while the user is actively typing on
 * Turkish (`tr-TR`, comma `,`) or English (`.`) soft/hardware keyboards.
 * Preserves trailing decimal point (`.` / `,`) and empty string `""` so Android
 * Backspace never snaps back or jumps cursor mid-edit.
 */
export function normalizeDecimalDraft(raw: string): string {
  if (!raw) return "";
  const compact = String(raw).replace(/\s+/g, "").replace(/,/g, ".");
  let out = "";
  let seenDot = false;
  for (let i = 0; i < compact.length; i += 1) {
    const ch = compact[i];
    if (ch >= "0" && ch <= "9") {
      out += ch;
    } else if (ch === "." && !seenDot) {
      seenDot = true;
      out += ".";
    } else if (ch === "-" && out.length === 0) {
      out += "-";
    }
  }
  return out;
}

/**
 * Parse Turkish (`0,5`, `3653,49`) or standard (`0.5`, `3653.49`) numeric strings
 * into clean IEEE-754 floats. Never treats comma as NaN.
 */
export function parseLocaleNumber(
  raw: string | number | null | undefined,
  fallback: number = Number.NaN
): number {
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? raw : fallback;
  }
  if (raw === null || raw === undefined) return fallback;
  const cleaned = String(raw).trim().replace(/\s+/g, "").replace(/,/g, ".");
  if (cleaned === "" || cleaned === "-" || cleaned === "." || cleaned === "-.") {
    return fallback;
  }
  const parsed = Number(cleaned);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export interface LocaleNumberInputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type"> {
  value: number | null | undefined;
  onValueChange: (val: number) => void;
  onEmptyValue?: () => void;
  minVal?: number;
  maxVal?: number;
  decimals?: number;
  fallbackOnBlur?: number;
}

/**
 * Drop-in replacement for `<input type="number">` that works identically across
 * Android `tr-TR` (`0,05`), iOS, and desktop keyboards without cursor jumps or `$50` snapbacks.
 */
export function LocaleNumberInput({
  value,
  onValueChange,
  onEmptyValue,
  minVal,
  maxVal,
  decimals,
  fallbackOnBlur,
  onFocus,
  onBlur,
  ...rest
}: LocaleNumberInputProps) {
  const formatVal = (v: number | null | undefined): string => {
    if (v === null || v === undefined || !Number.isFinite(v)) return "";
    return decimals !== undefined ? String(Number(v.toFixed(decimals))) : String(v);
  };

  const [draft, setDraft] = useState<string>(() => formatVal(value));
  const [focused, setFocused] = useState<boolean>(false);

  useEffect(() => {
    if (!focused) {
      setDraft(formatVal(value));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, focused, decimals]);

  const clamp = (n: number): number => {
    let v = n;
    if (minVal !== undefined && v < minVal) v = minVal;
    if (maxVal !== undefined && v > maxVal) v = maxVal;
    if (decimals !== undefined) v = Number(v.toFixed(decimals));
    return v;
  };

  return React.createElement("input", {
    ...rest,
    type: "text",
    inputMode: rest.inputMode ?? "decimal",
    value: draft,
    onFocus: (e: React.FocusEvent<HTMLInputElement>) => {
      setFocused(true);
      onFocus?.(e);
    },
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => {
      const norm = normalizeDecimalDraft(e.target.value);
      setDraft(norm);
      if (norm === "") {
        onEmptyValue?.();
        return;
      }
      if (norm.endsWith(".")) return;
      const parsed = parseLocaleNumber(norm);
      if (Number.isFinite(parsed)) {
        if (minVal !== undefined && parsed < minVal) return;
        onValueChange(maxVal !== undefined ? Math.min(maxVal, parsed) : parsed);
      }
    },
    onBlur: (e: React.FocusEvent<HTMLInputElement>) => {
      setFocused(false);
      if (draft.trim() === "" && onEmptyValue) {
        onEmptyValue();
        setDraft("");
      } else {
        const parsed = parseLocaleNumber(draft);
        if (Number.isFinite(parsed)) {
          const clean = clamp(parsed);
          onValueChange(clean);
          setDraft(String(clean));
        } else if (fallbackOnBlur !== undefined) {
          const clean = clamp(fallbackOnBlur);
          onValueChange(clean);
          setDraft(String(clean));
        } else {
          setDraft(formatVal(value));
        }
      }
      onBlur?.(e);
    },
  });
}
