import type { JournalRow } from '../api'
import { fmt } from '../api'

// Historique prédiction vs réalité. Le verdict compare la décision à 50 % (notable/calme)
// au mouvement réellement observé ; toujours icône + libellé, jamais la couleur seule.
function Verdict({ r }: { r: JournalRow }) {
  if (r.status === 'en_attente') return <span className="text-ink-2">⏳ en attente</span>
  if (r.status === 'non_comptee') return <span className="text-ink-2">➖ non comptée</span>
  const ok = (r.p_notable > 0.5) === r.realized_notable
  return ok ? <span className="text-good">✓ juste</span> : <span className="text-critical">✗ fausse</span>
}

export function JournalTable({ rows }: { rows: JournalRow[] }) {
  return (
    <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="journal-title">
      <h2 id="journal-title" className="text-sm font-medium text-ink-2">
        Journal — chaque prévision, puis ce qui s'est réellement passé 4 h plus tard
      </h2>
      {rows.length === 0 ? (
        <p className="mt-4 text-sm text-ink-2">Journal vide : la première prévision s'enregistre à l'affichage du radar.</p>
      ) : (
        <div className="mt-3 max-h-96 overflow-auto">
          <table className="tabular w-full min-w-[720px] text-left text-sm">
            <thead className="sticky top-0 bg-surface text-ink-2">
              <tr>
                <th className="py-2">Bougie (heure locale)</th><th>Prix</th><th>P(notable)</th>
                <th>Persistance</th><th>Annoncé</th><th>Mouvement réel</th><th>Réalisé</th><th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="border-t border-line">
                  <td className="py-1.5">{fmt.date(r.bar_time)}{r.source === 'auto' ? <span className="ml-1 text-xs text-ink-2">(auto)</span> : null}</td>
                  <td>{fmt.price(r.price_entry)}</td>
                  <td>{fmt.pct(r.p_notable)}</td>
                  <td className="text-ink-2">{fmt.pct(r.p_persistence)}</td>
                  <td>{r.p_notable > 0.5 ? '⚡ notable' : '😴 calme'}</td>
                  <td>{fmt.pct2(r.move_abs)}</td>
                  <td>{r.realized_notable == null ? '—' : r.realized_notable ? '⚡ notable' : '😴 calme'}</td>
                  <td><Verdict r={r} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
