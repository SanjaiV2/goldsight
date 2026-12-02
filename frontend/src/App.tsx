import { useCallback, useEffect, useState } from 'react'
import { api, type Calibration, type Candle, type JournalRow, type Radar, type TestState } from './api'
import { CalibrationChart } from './components/CalibrationChart'
import { Gauge } from './components/Gauge'
import { JournalTable } from './components/JournalTable'
import { PaperPage } from './components/PaperPage'
import { PriceChart } from './components/PriceChart'
import { TestPanel } from './components/TestPanel'

const REFRESH_MS = 60_000
type Tab = 'radar' | 'papier'
const tabFromHash = (): Tab => (window.location.hash === '#papier' ? 'papier' : 'radar')

export default function App() {
  const [radar, setRadar] = useState<Radar | null>(null)
  const [candles, setCandles] = useState<Candle[]>([])
  const [journal, setJournal] = useState<JournalRow[]>([])
  const [test, setTest] = useState<TestState | null>(null)
  const [calibration, setCalibration] = useState<Calibration | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>(tabFromHash)

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const refresh = useCallback(async () => {
    try {
      const [r, b] = await Promise.all([api.radar(), api.bars(120)])
      setRadar(r)
      setCandles(b)
      const [j, t, c] = await Promise.all([api.journal(), api.test(), api.calibration()])
      setJournal(j)
      setTest(t)
      setCalibration(c)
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

  return (
    <div className="mx-auto max-w-6xl space-y-5 px-4 py-6">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <h1 className="text-2xl font-semibold">GOLDSIGHT · radar de volatilité du gold</h1>
        <span className="text-xs text-ink-2">
          {radar ? `Modèle ${radar.model_version}` : ''} · rafraîchi chaque minute
        </span>
      </header>

      <nav className="flex gap-1 border-b border-line text-sm" aria-label="Sections">
        {([['radar', 'Radar de volatilité'], ['papier', 'Trading papier']] as const).map(([k, label]) => (
          <a key={k} href={`#${k}`} aria-current={tab === k ? 'page' : undefined}
            className={`-mb-px border-b-2 px-3 py-2 ${tab === k ? 'border-series font-medium' : 'border-transparent text-ink-2 hover:text-ink'}`}>
            {label}
          </a>
        ))}
      </nav>

      {tab === 'papier' ? <PaperPage /> : (<>
      <div role="note" className="rounded-xl border border-line bg-warn-bg px-5 py-3 text-warn-ink">
        <strong>⚠️ Prévision de volatilité, pas de direction.</strong> Ce radar estime seulement si le
        gold va beaucoup bouger (à la hausse <em>ou</em> à la baisse) dans les 4 prochaines heures.
        Aucun conseil d'achat ou de vente. Analyse statistique expérimentale : nos tests ont montré
        qu'elle ne donne <strong>aucun avantage de trading après frais</strong>.
      </div>

      {error && <p className="rounded-md border border-line bg-surface px-4 py-2 text-sm text-critical">⚠ Données indisponibles : {error}</p>}

      <TestPanel test={test} onChange={refresh} />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <Gauge radar={radar} />
        <PriceChart candles={candles} />
      </div>

      <JournalTable rows={journal} />

      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <CalibrationChart data={calibration} />
        <section className="rounded-xl border border-line bg-surface p-6 text-sm leading-relaxed" aria-labelledby="read-title">
          <h2 id="read-title" className="text-sm font-medium text-ink-2">Comment juger si « ça marche »</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5">
            <li>
              <strong>Calibration</strong> : quand le radar annonce ~70 %, un mouvement notable doit
              survenir ~70 % du temps. Les points doivent suivre la diagonale ; avec peu de
              prévisions résolues, ils s'en écartent par simple hasard.
            </li>
            <li>
              <strong>Référence « persistance »</strong> : la probabilité que donnerait la seule
              volatilité récente (ATR 14 h). Le modèle n'a d'intérêt que s'il fait mieux qu'elle
              (Brier plus bas dans le bilan).
            </li>
            <li>
              <strong>Une semaine ne prouve rien</strong> : ~100 prévisions horaires dont les fenêtres
              se chevauchent, soit ~25-30 observations indépendantes. Le bilan reste verrouillé
              7 jours pour ne pas conclure trop tôt.
            </li>
            <li>
              Prévisions sans bougie à T+4 h (pause quotidienne, week-end) : <em>non comptées</em>,
              comme à l'entraînement.
            </li>
          </ul>
        </section>
      </div>

      <footer className="pb-6 text-xs text-ink-2">
        « Mouvement notable » = |variation du prix sur 4 h| au-dessus de la médiane historique
        (2016-2022). Probabilités issues d'un modèle LightGBM dont la calibration a été vérifiée
        hors échantillon ; le vrai juge est la courbe de calibration en direct ci-dessus.
      </footer>
      </>)}
    </div>
  )
}
