export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export function fmtUsd(v: number): string {
  return v.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 2 })
}

export function fmtMs(ms: number): string {
  if (!Number.isFinite(ms)) return '—'
  const total = Math.max(0, Math.floor(ms / 1000))
  const m = Math.floor(total / 60)
  const s = total % 60
  const tenths = Math.floor((ms % 1000) / 100)
  return `${m}:${String(s).padStart(2, '0')}.${tenths}`
}

export function fmtInt(v: number): string {
  return Math.round(v).toLocaleString('en-US')
}

export function fmtCi(ci: [number, number] | undefined | null): string {
  if (!ci) return ''
  return `[${fmtPct(ci[0], 0)}–${fmtPct(ci[1], 0)}]`
}
