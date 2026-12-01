// Client typé de l'API FastAPI du radar (mêmes champs que les schémas Pydantic).

export interface Radar {
  market_open: boolean
  bar_time: string | null
  target_time: string | null
  price: number | null
  p_notable: number | null
  p_persistence: number | null
  label: 'notable' | 'calme' | null
  threshold_pct: number
  model_version: string
  journal_id: number | null
  disclaimer: string
}

export interface Candle {
  time: number
  open: number
  high: number
  low: number
  close: number
}

export interface JournalRow {
  id: number
  created_at: string
  bar_time: string
  target_time: string
  price_entry: number
  p_notable: number
  p_persistence: number
  threshold: number
  model_version: string
  source: 'affichage' | 'auto'
  status: 'en_attente' | 'resolue' | 'non_comptee'
  price_exit: number | null
  move_abs: number | null
  realized_notable: boolean | null
  resolved_at: string | null
}

export interface TestState {
  running: boolean
  started_at: string | null
  ends_at: string | null
  day: number | null
  days_left: number | null
  locked: boolean
}

export interface CalibrationBin {
  bin_low: number
  bin_high: number
  n: number
  p_mean: number | null
  observed: number | null
}

export interface Calibration {
  n: number
  bins: CalibrationBin[]
  warning: string
}

export interface Bilan {
  started_at: string
  ends_at: string
  n_predictions: number
  n_resolved: number
  n_not_counted: number
  notable_rate?: number
  mean_p?: number
  accuracy?: number
  brier_model?: number
  brier_persistence?: number
  brier_constant_50?: number
  model_beats_persistence?: boolean
  calibration?: CalibrationBin[]
  warning: string
}

export class LockedError extends Error {
  endsAt: string | null
  constructor(endsAt: string | null) {
    super('Bilan verrouillé')
    this.endsAt = endsAt
  }
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (res.status === 423) {
    const body = await res.json()
    throw new LockedError(body.detail?.ends_at ?? null)
  }
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`${res.status} : ${text}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  radar: () => getJson<Radar>('/api/radar'),
  bars: (hours = 120) => getJson<Candle[]>(`/api/bars?hours=${hours}`),
  journal: () => getJson<JournalRow[]>('/api/journal?limit=300'),
  test: () => getJson<TestState>('/api/test'),
  startTest: () => getJson<TestState>('/api/test/start', { method: 'POST' }),
  calibration: () => getJson<Calibration>('/api/calibration'),
  bilan: () => getJson<Bilan>('/api/bilan'),
}

// ---------------------------------------------------------------- formats (fr-FR)

const pctFmt = new Intl.NumberFormat('fr-FR', { style: 'percent', maximumFractionDigits: 0 })
const pct2Fmt = new Intl.NumberFormat('fr-FR', { style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2 })
const priceFmt = new Intl.NumberFormat('fr-FR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const dateFmt = new Intl.DateTimeFormat('fr-FR', {
  weekday: 'short', day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit',
})
const timeFmt = new Intl.DateTimeFormat('fr-FR', { hour: '2-digit', minute: '2-digit' })

export const fmt = {
  pct: (x: number | null | undefined) => (x == null ? '—' : pctFmt.format(x)),
  pct2: (x: number | null | undefined) => (x == null ? '—' : pct2Fmt.format(x)),
  price: (x: number | null | undefined) => (x == null ? '—' : `${priceFmt.format(x)} $`),
  date: (s: string | null | undefined) => (s ? dateFmt.format(new Date(s)) : '—'),
  time: (s: string | null | undefined) => (s ? timeFmt.format(new Date(s)) : '—'),
  num: (x: number | null | undefined, d = 3) =>
    x == null ? '—' : x.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }),
}
