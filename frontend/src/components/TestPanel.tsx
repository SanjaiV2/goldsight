import { useEffect, useState } from 'react'
import { api, fmt, LockedError, type Bilan, type TestState } from '../api'

// Compte à rebours du test de 7 jours + bilan officiel verrouillé jusqu'à la fin.
export function TestPanel({ test, onChange }: { test: TestState | null; onChange: () => void }) {
  const [bilan, setBilan] = useState<Bilan | null>(null)
  const [error, setError] = useState<string | null>(null)
  const finished = test?.started_at != null && !test.running

  useEffect(() => {
    if (!finished) return
    api.bilan().then(setBilan).catch((e) => setError(e instanceof LockedError ? null : String(e)))
  }, [finished, test?.ends_at])

  const start = async () => {
    try { await api.startTest(); onChange() } catch (e) { setError(String(e)) }
  }

  return (
    <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="test-title">
      <h2 id="test-title" className="text-sm font-medium text-ink-2">Test en conditions réelles (7 jours)</h2>
      {!test || test.started_at == null ? (
        <div className="mt-3 flex flex-wrap items-center gap-4">
          <p className="text-sm">Aucun test en cours. Le bilan officiel se déverrouille 7 jours après le lancement.</p>
          <button onClick={start} className="rounded-md bg-series px-4 py-2 text-sm font-medium text-white hover:opacity-90">
            Démarrer le test de 7 jours
          </button>
        </div>
      ) : test.running ? (
        <div className="mt-3">
          <p className="text-lg font-medium">
            Test en cours — J+{test.day} / 7, bilan dans {test.days_left} jour{(test.days_left ?? 0) > 1 ? 's' : ''}
          </p>
          <div className="mt-3 h-2 w-full rounded-full" style={{ background: 'var(--track)' }}
            role="meter" aria-valuemin={0} aria-valuemax={7} aria-valuenow={test.day ?? 0} aria-label="Avancement du test">
            <div className="h-2 rounded-full bg-series" style={{ width: `${((test.day ?? 0) / 7) * 100}%` }} />
          </div>
          <p className="mt-3 text-sm text-ink-2">
            🔒 Bilan officiel verrouillé jusqu'au {fmt.date(test.ends_at)} — pour ne pas conclure sur quelques
            prévisions. Le journal et la calibration restent consultables en direct.
          </p>
        </div>
      ) : finished && bilan ? (
        <div className="mt-3 space-y-3">
          <p className="text-lg font-medium">Test terminé — bilan du {fmt.date(bilan.started_at)} au {fmt.date(bilan.ends_at)}</p>
          <dl className="tabular grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-4">
            <dt className="text-ink-2">Prévisions</dt><dd>{bilan.n_predictions}</dd>
            <dt className="text-ink-2">Résolues</dt><dd>{bilan.n_resolved} ({bilan.n_not_counted} non comptées)</dd>
            <dt className="text-ink-2">Part réellement notable</dt><dd>{fmt.pct(bilan.notable_rate)}</dd>
            <dt className="text-ink-2">Probabilité moyenne annoncée</dt><dd>{fmt.pct(bilan.mean_p)}</dd>
            <dt className="text-ink-2">Décisions justes (seuil 50 %)</dt><dd>{fmt.pct(bilan.accuracy)}</dd>
            <dt className="text-ink-2">Brier modèle</dt><dd>{fmt.num(bilan.brier_model)}</dd>
            <dt className="text-ink-2">Brier persistance</dt><dd>{fmt.num(bilan.brier_persistence)}</dd>
            <dt className="text-ink-2">Brier « toujours 50 % »</dt><dd>{fmt.num(bilan.brier_constant_50)}</dd>
          </dl>
          {bilan.model_beats_persistence != null && (
            <p className="text-sm font-medium">
              {bilan.model_beats_persistence ? '✓ Le modèle a fait mieux que la persistance (Brier plus bas).' : '✗ Le modèle n’a pas fait mieux que la persistance.'}
            </p>
          )}
          <p className="text-xs text-ink-2">⚠️ {bilan.warning}</p>
          <button onClick={start} className="rounded-md border border-line px-3 py-1.5 text-sm">Lancer un nouveau test</button>
        </div>
      ) : (
        <p className="mt-3 text-sm text-ink-2">Chargement du bilan…</p>
      )}
      {error && <p className="mt-2 text-sm text-critical">⚠ {error}</p>}
    </section>
  )
}
