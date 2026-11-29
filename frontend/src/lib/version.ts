"use client";

/**
 * Authoritative Frontend Single Source of Truth (`SSOT`) for Engine Version & AI Training Cycle.
 *
 * RULES:
 * 1. `FALLBACK_ENGINE_VERSION` mirrors `backend/app/core/version.py` (`ENGINE_VERSION = "v11.0"`),
 *    and automatically hydrates from `/api/system/version`, `/api/evolution/status`, `/ws/stream`,
 *    and `/api/test-hub/latest-report`.
 * 2. NEVER concatenate `generation` onto version as a decimal (e.g. NEVER `v11.0.9` or `v10.9`).
 *    Always display: `Motor: v11.0 · Eğitim Turu: #9`.
 */

import { useEffect, useSyncExternalStore } from "react";
import { getApiBase } from "@/lib/api";

export const FALLBACK_ENGINE_VERSION = "v11.0";
export const ENGINE_CODENAME = "Kurumsal Quant";

interface VersionSnapshot {
  version: string;
  codename: string;
  generation: number;
}

let _snapshot: VersionSnapshot = {
  version: FALLBACK_ENGINE_VERSION,
  codename: ENGINE_CODENAME,
  generation: 1,
};

let _hydratedFromServer = false;
let _inflightFetch: Promise<void> | null = null;
const _listeners = new Set<() => void>();

function _emit(): void {
  _listeners.forEach((fn) => {
    try {
      fn();
    } catch {
      // ignore listener errors
    }
  });
}

export function normalizeEngineVersion(raw?: string | null): string {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return _snapshot.version || FALLBACK_ENGINE_VERSION;
  // Guard against legacy DB payloads or decimal generation concatenation
  if (/^v(7|8|9|10)(\.\d+)?$/i.test(trimmed)) {
    return _snapshot.version || FALLBACK_ENGINE_VERSION;
  }
  return trimmed;
}

export function normalizeGeneration(raw?: number | string | null): number {
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 1) return _snapshot.generation || 1;
  return Math.max(1, Math.floor(n));
}

export function formatEngineCycleBadgeTr(
  version?: string | null,
  generation?: number | string | null
): string {
  const v = normalizeEngineVersion(version);
  const g = normalizeGeneration(generation);
  return `Motor: ${v} · Eğitim Turu: #${g}`;
}

export function hydrateEngineVersion(payload?: {
  version?: string | null;
  engine_version?: string | null;
  codename?: string | null;
  generation?: number | null;
  brain_generation?: number | null;
} | null): void {
  if (!payload) return;
  const candidateVer = normalizeEngineVersion(payload.engine_version || payload.version);
  const candidateGen =
    payload.brain_generation != null
      ? normalizeGeneration(payload.brain_generation)
      : payload.generation != null
      ? normalizeGeneration(payload.generation)
      : _snapshot.generation;
  const candidateCode = (payload.codename || _snapshot.codename || ENGINE_CODENAME).trim();

  if (
    candidateVer !== _snapshot.version ||
    candidateGen !== _snapshot.generation ||
    candidateCode !== _snapshot.codename
  ) {
    _snapshot = {
      version: candidateVer,
      codename: candidateCode,
      generation: candidateGen,
    };
    _emit();
  }
}

export function getEngineVersionSnapshot(): VersionSnapshot {
  return _snapshot;
}

function _subscribe(listener: () => void): () => void {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

export async function fetchSystemVersionOnce(): Promise<void> {
  if (_hydratedFromServer || typeof window === "undefined") return;
  if (_inflightFetch) return _inflightFetch;
  _inflightFetch = (async () => {
    try {
      const res = await fetch(`${getApiBase()}/api/system/version`, { cache: "no-store" });
      if (res.ok) {
        const data = (await res.json()) as {
          version?: string;
          engine_version?: string;
          codename?: string;
          generation?: number;
          brain_generation?: number;
        };
        _hydratedFromServer = true;
        hydrateEngineVersion(data);
      }
    } catch {
      // keep fallback cleanly when offline
    } finally {
      _inflightFetch = null;
    }
  })();
  return _inflightFetch;
}

export function useEngineVersion(): VersionSnapshot & { badgeTr: string } {
  const snap = useSyncExternalStore(_subscribe, getEngineVersionSnapshot, getEngineVersionSnapshot);
  useEffect(() => {
    void fetchSystemVersionOnce();
  }, []);
  return {
    ...snap,
    badgeTr: formatEngineCycleBadgeTr(snap.version, snap.generation),
  };
}
