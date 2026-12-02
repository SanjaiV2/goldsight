import { useCallback, useEffect, useMemo, useState } from 'react'
import { fmt, LockedError } from '../api'
import { paperApi, signedFmt, type PaperSession, type PaperTrade, type PaperVerdict, type Sizing } from '../paperApi'
import { PnlChart, type PnlSeries } from './PnlChart'

const REFRESH_MS = 60_000
const toSec = (s: string) => Math.floor(new Date(s).getTime() / 1000)

const SIZING_LABEL: Record<Sizing, string> = {
  fixe: 'fixe (1)',
  vol_inverse: '∝ 1 / volatilité prédite (risque constant)',
  vol_proportionnelle: '∝ volatilité prédite',
}

function StartForm({ session, onStarted }: { session: PaperSession; onStarted: () => void }) {
  const d = session.default_config
  const [threshold, setThreshold] = useState(Math.round(d.threshold * 100))
  const [lookback, setLookback] = useState(d.lookback)
  const [sizing, setSizing] = useState<Sizing>(d.sizing)
  const [error, setError] = useState<string | null>(null)

  const start = async () => {
    try {
      await paperApi.start({ threshold: threshold / 100, lookback, sizing })
      onStarted()
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="mt-3 space-y-3 text-sm">
      <p>
        Règle : à chaque bougie H1 close, si P(notable) ≥ seuil, position <strong>simulée</strong> dans le sens
        du rendement des N dernières bougies, sortie 4 h plus tard, une position à la fois. Les réglages sont
        <strong> figés</strong> au lancement.
      </p>
      <div className="flex flex-wrap items-end gap-4">
        <label className="flex flex-col gap-1">
          <span className="text-ink-2">Seuil P(notable) (%)</span>
          <input type="number" min={1} max={99} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-24 rounded-md border border-line bg-surface px-2 py-1" />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-ink-2">Tendance sur N bougies</span>
          <input type="number" min={1} max={240} value={lookback} onChange={(e) => setLookback(Number(e.target.value))}
            className="w-24 rounded-md border border-line bg-surface px-2 py-1" />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-ink-2">Taille</span>
          <select value={sizing} onChange={(e) => setSizing(e.target.value as Sizing)}
            className="rounded-md border border-line bg-surface px-2 py-1">
            {(Object.keys(SIZING_LABEL) as Sizing[]).map((k) => (
              <option key={k} value={k} disabled={k !== 'fixe' && !session.sizer_available}>{SIZING_LABEL[k]}</option>
            ))}
          </select>
        </label>
        <button onClick={start} className="rounded-md bg-series px-4 py-2 font-medium text-white hover:opacity-90">
          Démarrer 7 jours de trading papier
        </button>
      </div>
      <p className="text-xs text-ink-2">
        Frais par trade : spread {d.spread_bps} bp (médiane mesurée en phase 3) + swap {d.swap_bps} bp par rollover
        (17 h New York, ×3 le mercredi).
      </p>
      {error && <p className="text-critical">⚠ {error}</p>}
    </div>
  )
}

function Direction({ d }: { d: number }) {
  return d > 0 ? <span>▲ achat</span> : d < 0 ? <span>▼ vente</span> : <span>—</span>
}

function TradesTable({ trades }: { trades: PaperTrade[] }) {
  return (
    <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="trades-title">
      <h2 id="trades-title" className="text-sm font-medium text-ink-2">Journal des trades simulés (en direct)</h2>
      {trades.length === 0 ? (
        <p className="mt-4 text-sm text-ink-2">Aucun trade pour l'instant.</p>
      ) : (
        <div className="mt-3 max-h-96 overflow-auto">
          <table className="tabular w-full min-w-[860px] text-left text-sm">
            <thead className="sticky top-0 bg-surface text-ink-2">
              <tr>
                <th className="py-2">Entrée (heure locale)</th><th>Sens</th><th>P(notable)</th><th>Taille</th>
                <th>Prix entrée</th><th>Prix sortie (T+4 h)</th><th>Brut</th><th>Frais</th><th>Net</th><th>Net cumulé</th>
              </tr>
            </thead>
            <tbody>
              {trades.map((t) => (
                <tr key={t.id} className="border-t border-line">
                  <td className="py-1.5">{fmt.date(t.bar_time)}</td>
                  <td><Direction d={t.direction} /></td>
                  <td>{fmt.pct(t.p_notable)}</td>
                  <td>{t.size.toFixed(2)}</td>
                  <td>{fmt.price(t.price_entry)}</td>
                  <td>{t.status === 'en_attente' ? <span className="text-ink-2">⏳ {fmt.time(t.target_time)}</span>
                    : t.status === 'non_comptee' ? <span className="text-ink-2">➖ non compté</span> : fmt.price(t.price_exit)}</td>
                  <td>{signedFmt(t.pnl_gross_bps, 1, ' bp')}</td>
                  <td className="text-ink-2">−{t.cost_bps.toFixed(1)} bp</td>
                  <td className={t.pnl_net_bps == null ? '' : t.pnl_net_bps > 0 ? 'text-good' : 'text-critical'}>
                    {signedFmt(t.pnl_net_bps, 1, ' bp')}
                  </td>
                  <td>{signedFmt(t.cum_net_pct, 2, ' %')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="mt-2 text-xs text-ink-2">1 bp = 0,01 % du nominal. Brut = avant frais ; net = après spread et swap.</p>
    </section>
  )
}

function VerdictPanel({ v }: { v: PaperVerdict }) {
  const labels: Record<string, string> = {
    P1_bat_ne_rien_faire: 'P1 — gain net > 0 (bat « ne rien faire »)',
    P2_bat_aleatoire_q95: 'P2 — au-dessus de 95 % des stratégies aléatoires au même nombre de trades',
    P3_positif_frais_x2: 'P3 — encore positif avec des frais doublés',
    P4_au_moins_30_trades: 'P4 — au moins 30 trades',
  }
  const title = v.verdict === 'favorable' ? '✓ Favorable (à confirmer, ne prouve rien seul)'
    : v.verdict === 'insuffisant' ? '➖ Échantillon insuffisant' : '✗ Pas d’avantage'
  return (
    <div className="mt-3 space-y-3 text-sm">
      <p className="text-lg font-medium">Verdict : {title}</p>
      <dl className="tabular grid grid-cols-2 gap-x-6 gap-y-1 sm:grid-cols-4">
        <dt className="text-ink-2">Trades résolus</dt><dd>{v.n_trades} ({v.n_not_counted ?? 0} non comptés)</dd>
        <dt className="text-ink-2">Taux de réussite net / brut</dt><dd>{fmt.pct(v.hit_rate_net)} / {fmt.pct(v.hit_rate_gross)}</dd>
        <dt className="text-ink-2">Total brut</dt><dd>{signedFmt(v.total_gross_pct, 2, ' %')}</dd>
        <dt className="text-ink-2">Total net</dt><dd className="font-medium">{signedFmt(v.total_net_pct, 2, ' %')}</dd>
        <dt className="text-ink-2">Net / trade</dt><dd>{signedFmt(v.mean_net_bps, 2, ' bp')}</dd>
        <dt className="text-ink-2">Frais / trade</dt><dd>{signedFmt(v.mean_cost_bps, 2, ' bp')}</dd>
        <dt className="text-ink-2">Net, frais ×2</dt><dd>{signedFmt(v.total_net_2x_pct, 2, ' %')}</dd>
        <dt className="text-ink-2">Drawdown max</dt><dd>{signedFmt(v.max_dd_pct, 2, ' %')}</dd>
        <dt className="text-ink-2">Aléatoire : moyenne [5 % ; 95 %]</dt>
        <dd>{signedFmt(v.random_mean_pct, 2, ' %')} [{signedFmt(v.random_q05_pct, 2)} ; {signedFmt(v.random_q95_pct, 2)}]</dd>
        <dt className="text-ink-2">Rang de la règle parmi les aléatoires</dt><dd>{fmt.pct(v.random_percentile)}</dd>
      </dl>
      <ul className="space-y-1">
        {Object.entries(v.checks ?? {}).map(([k, ok]) => (
          <li key={k}>{ok ? '✓' : '✗'} {labels[k] ?? k}</li>
        ))}
      </ul>
      <p className="text-xs text-ink-2">⚠️ {v.warning}</p>
    </div>
  )
}

export function PaperPage() {
  const [session, setSession] = useState<PaperSession | null>(null)
  const [trades, setTrades] = useState<PaperTrade[]>([])
  const [verdict, setVerdict] = useState<PaperVerdict | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [s, t] = await Promise.all([paperApi.session(), paperApi.trades()])
      setSession(s)
      setTrades(t)
      if (s.started_at && !s.running) {
        setVerdict(await paperApi.verdict().catch((e) => (e instanceof LockedError ? null : Promise.reject(e))))
      } else {
        setVerdict(null)
      }
      setError(null)
    } catch (e) {
      setError(String(e))
    }
  }, [])

  useEffect(() => {
    // synchronisation avec un système externe (l'API) : les setState ont lieu après les fetch
    // oxlint-disable-next-line react/set-state-in-effect
    refresh()
    const id = setInterval(refresh, REFRESH_MS)
    return () => clearInterval(id)
  }, [refresh])

  const series = useMemo<PnlSeries[]>(() => {
    const pts = (xs: { time: string; value: number }[]) => xs.map((p) => ({ time: toSec(p.time), value: p.value }))
    if (verdict?.curves) {
      const c = verdict.curves
      return [
        { label: 'aléatoire q95', points: pts(c.random_q95), role: 'band' },
        { label: 'aléatoire q05', points: pts(c.random_q05), role: 'band' },
        { label: 'aléatoire (médiane)', points: pts(c.random_median), role: 'context' },
        { label: 'brut', points: pts(c.gross), role: 'context' },
        { label: 'règle (net)', points: pts(c.net), role: 'main' },
      ]
    }
    const done = [...trades].reverse().filter((t) => t.status === 'resolue' && t.cum_net_pct != null)
    return [
      { label: 'brut', points: done.map((t) => ({ time: toSec(t.bar_time), value: t.cum_gross_pct! })), role: 'context' },
      { label: 'règle (net)', points: done.map((t) => ({ time: toSec(t.bar_time), value: t.cum_net_pct! })), role: 'main' },
    ]
  }, [trades, verdict])

  const s = session?.summary
  return (
    <div className="space-y-5">
      <div role="note" className="rounded-xl border border-line bg-warn-bg px-5 py-3 text-warn-ink">
        <strong>⚠️ Trading papier : rien n'est réellement acheté ni vendu.</strong>{' '}
        {session?.disclaimer ?? ''} Ce n'est pas un conseil d'investissement.
      </div>

      {error && <p className="rounded-md border border-line bg-surface px-4 py-2 text-sm text-critical">⚠ {error}</p>}

      <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="paper-title">
        <h2 id="paper-title" className="text-sm font-medium text-ink-2">Session de trading papier (7 jours)</h2>
        {!session ? (
          <p className="mt-3 text-sm text-ink-2">Chargement…</p>
        ) : session.started_at == null || (!session.running && !verdict) ? (
          <StartForm session={session} onStarted={refresh} />
        ) : session.running ? (
          <div className="mt-3 space-y-2 text-sm">
            <p className="text-lg font-medium">
              En cours — J+{session.day} / 7, verdict dans {session.days_left} jour{(session.days_left ?? 0) > 1 ? 's' : ''}
            </p>
            <p className="text-ink-2">
              Seuil {fmt.pct(session.config?.threshold)} · tendance {session.config?.lookback} bougies · taille{' '}
              {session.config ? SIZING_LABEL[session.config.sizing] : '—'} · spread {session.config?.spread_bps} bp
            </p>
            <p className="tabular">
              {s?.n_trades ?? 0} trades ({s?.n_open ?? 0} ouverts, {s?.n_resolved ?? 0} résolus) sur {s?.n_decisions ?? 0} bougies
              évaluées · cumul brut {signedFmt(s?.total_gross_pct, 2, ' %')} · <strong>net {signedFmt(s?.total_net_pct, 2, ' %')}</strong>
            </p>
            <p className="text-ink-2">
              🔒 Comparaison avec l'aléatoire, taux de réussite et verdict verrouillés jusqu'au {fmt.date(session.ends_at)}.
            </p>
          </div>
        ) : verdict ? (
          <>
            <VerdictPanel v={verdict} />
            <div className="mt-4 border-t border-line pt-4">
              <StartForm session={session} onStarted={refresh} />
            </div>
          </>
        ) : null}
      </section>

      <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="pnl-title">
        <h2 id="pnl-title" className="text-sm font-medium text-ink-2">
          P&amp;L cumulé (% du nominal) — {verdict ? 'règle vs aléatoire au même nombre de trades vs ne rien faire (0)' : 'règle, brut et net de frais'}
        </h2>
        <PnlChart series={series} />
        <p className="mt-2 text-xs text-ink-2">
          Trait plein : la règle, net de frais. Tirets : brut{verdict ? ' et médiane des stratégies aléatoires' : ''}.
          {verdict ? ' Pointillés : 5 % et 95 % des aléatoires.' : ''} La ligne 0 = ne rien faire.
        </p>
      </section>

      <TradesTable trades={trades} />
    </div>
  )
}
