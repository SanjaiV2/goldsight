import type { Radar } from '../api'
import { fmt } from '../api'

// Jauge en arc : une seule mesure (probabilité) contre une limite (100 %).
// Remplissage et piste dans la même teinte (bleu) : « notable » n'est ni bon ni mauvais,
// donc pas de rouge/vert. Repère à 50 % = seuil de décision notable/calme.
const R = 90
const CX = 110
const CY = 105
const STROKE = 16

function arc(from: number, to: number): string {
  const a0 = Math.PI * (1 - from)
  const a1 = Math.PI * (1 - to)
  const x0 = CX + R * Math.cos(a0)
  const y0 = CY - R * Math.sin(a0)
  const x1 = CX + R * Math.cos(a1)
  const y1 = CY - R * Math.sin(a1)
  return `M ${x0} ${y0} A ${R} ${R} 0 0 1 ${x1} ${y1}`
}

export function Gauge({ radar }: { radar: Radar | null }) {
  const p = radar?.p_notable ?? null
  const open = radar?.market_open ?? false
  const notable = radar?.label === 'notable'
  const tick = Math.PI / 2 // 50 %
  return (
    <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="gauge-title">
      <h2 id="gauge-title" className="text-sm font-medium text-ink-2">
        Mouvement de plus de {radar ? radar.threshold_pct.toLocaleString('fr-FR', { maximumFractionDigits: 2 }) : '—'} %
        dans les 4 prochaines heures (dans un sens ou dans l'autre)
      </h2>
      <div className="mt-2 flex flex-col items-center">
        <svg viewBox="0 -24 220 146" className="w-full max-w-sm" role="img"
          aria-label={p == null ? 'Pas de prévision' : `Probabilité de mouvement notable : ${fmt.pct(p)}`}>
          <path d={arc(0, 1)} stroke="var(--track)" strokeWidth={STROKE} fill="none" strokeLinecap="round" />
          {p != null && p > 0.005 && (
            <path d={arc(0, p)} stroke="var(--series)" strokeWidth={STROKE} fill="none" strokeLinecap="round" />
          )}
          <line x1={CX + (R - 14) * Math.cos(tick)} y1={CY - (R - 14) * Math.sin(tick)}
            x2={CX + (R + 14) * Math.cos(tick)} y2={CY - (R + 14) * Math.sin(tick)}
            stroke="var(--ink-2)" strokeWidth={2} />
          <text x={CX} y={CY - R - 18} textAnchor="middle" fontSize="10" fill="var(--ink-2)">50 %</text>
          <text x={CX - R} y={CY + 14} textAnchor="middle" fontSize="10" fill="var(--ink-2)">0 %</text>
          <text x={CX + R} y={CY + 14} textAnchor="middle" fontSize="10" fill="var(--ink-2)">100 %</text>
        </svg>
        <p className="-mt-14 text-6xl font-semibold text-ink">{open ? fmt.pct(p) : '—'}</p>
        <p className="mt-3 text-xl font-medium">
          {!radar ? 'Chargement…' : !open ? '🌙 Marché fermé' : notable ? '⚡ Mouvement probable' : '😴 Calme'}
        </p>
      </div>
      {radar && open && (
        <dl className="mt-5 grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
          <dt className="text-ink-2">Dernière bougie close</dt>
          <dd className="tabular whitespace-nowrap text-right">
            {fmt.date(radar.bar_time)}–{fmt.time(radar.bar_time ? new Date(new Date(radar.bar_time).getTime() + 3600e3).toISOString() : null)}
          </dd>
          <dt className="text-ink-2">Prix à la clôture</dt>
          <dd className="tabular whitespace-nowrap text-right">{fmt.price(radar.price)}</dd>
          <dt className="text-ink-2">Vérification (clôture T+4 h)</dt>
          <dd className="tabular whitespace-nowrap text-right">{fmt.date(radar.target_time ? new Date(new Date(radar.target_time).getTime() + 3600e3).toISOString() : null)}</dd>
          <dt className="text-ink-2">Référence « persistance »</dt>
          <dd className="tabular text-right">{fmt.pct(radar.p_persistence)}</dd>
        </dl>
      )}
      {radar && !open && (
        <p className="mt-4 text-center text-sm text-ink-2">
          Pas de prévision hors séance (week-end, férié ou pause quotidienne).
        </p>
      )}
    </section>
  )
}
