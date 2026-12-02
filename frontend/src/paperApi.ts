// Client typé de l'API du trading papier (/api/paper), mêmes champs que les schémas Pydantic.
import { LockedError } from './api'

export type Sizing = 'fixe' | 'vol_inverse' | 'vol_proportionnelle'

export interface PaperConfig {
  threshold: number
  lookback: number
  sizing: Sizing
  spread_bps: number
  swap_bps: number
  model_version?: string
}

export interface PaperSummary {
  n_decisions: number
  n_trades: number
  n_open: number
  n_resolved: number
  n_not_counted?: number
  total_gross_pct?: number
  total_net_pct?: number
}

export interface PaperSession {
  running: boolean
  started_at: string | null
  ends_at: string | null
  day: number | null
  days_left: number | null
  locked: boolean
  config: PaperConfig | null
  default_config: PaperConfig
  sizer_available: boolean
  summary: PaperSummary
  disclaimer: string
}

export interface PaperTrade {
  id: number
  bar_time: string
  target_time: string
  direction: number
  p_notable: number
  trend: number | null
  size: number
  price_entry: number
  price_exit: number | null
  status: 'en_attente' | 'resolue' | 'non_comptee'
  cost_bps: number
  pnl_gross_bps: number | null
  pnl_net_bps: number | null
  cum_gross_pct: number | null
  cum_net_pct: number | null
}

export interface CurvePoint {
  time: string
  value: number
}

export interface PaperVerdict {
  started_at: string
  ends_at: string
  config: PaperConfig
  criteria: string
  n_decisions: number
  n_trades: number
  n_not_counted?: number
  n_opportunities?: number
  hit_rate_net?: number | null
  hit_rate_gross?: number | null
  total_gross_pct?: number
  total_net_pct?: number
  total_net_2x_pct?: number
  mean_gross_bps?: number | null
  mean_net_bps?: number | null
  mean_cost_bps?: number | null
  max_dd_pct?: number
  random_mean_pct?: number | null
  random_q05_pct?: number
  random_q95_pct?: number
  random_percentile?: number | null
  checks?: Record<string, boolean>
  verdict: 'favorable' | 'non' | 'insuffisant'
  curves?: Record<'net' | 'gross' | 'random_median' | 'random_q05' | 'random_q95', CurvePoint[]>
  warning: string
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (res.status === 423) {
    const body = await res.json()
    throw new LockedError(body.detail?.ends_at ?? null)
  }
  if (!res.ok) {
    const body = await res.text()
    let msg = body
    try { msg = JSON.parse(body).detail ?? body } catch { /* texte brut */ }
    throw new Error(`${res.status} : ${msg}`)
  }
  return res.json() as Promise<T>
}

export const paperApi = {
  session: () => getJson<PaperSession>('/api/paper/session'),
  start: (cfg: Partial<PaperConfig>) =>
    getJson<PaperSession>('/api/paper/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    }),
  trades: () => getJson<PaperTrade[]>('/api/paper/trades?limit=500'),
  verdict: () => getJson<PaperVerdict>('/api/paper/verdict'),
}

export const signedFmt = (x: number | null | undefined, d = 2, unit = '') =>
  x == null ? '—' : `${x > 0 ? '+' : ''}${x.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d })}${unit}`
