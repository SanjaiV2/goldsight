import { useState } from 'react'
import type { Calibration } from '../api'
import { fmt } from '../api'

// Fiabilité en direct : pour chaque classe de probabilité annoncée, fréquence réellement
// observée. Sur la diagonale = probabilités honnêtes. Une seule série (pas de légende) ;
// diagonale de référence en gris ; info-bulle par point ; tableau en dessous.
const W = 320
const H = 260
const M = { l: 44, r: 22, t: 12, b: 36 }
const x = (v: number) => M.l + v * (W - M.l - M.r)
const y = (v: number) => H - M.b - v * (H - M.t - M.b)

export function CalibrationChart({ data }: { data: Calibration | null }) {
  const [hover, setHover] = useState<number | null>(null)
  const pts = (data?.bins ?? []).filter((b) => b.n > 0 && b.p_mean != null && b.observed != null)
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  return (
    <section className="rounded-xl border border-line bg-surface p-6" aria-labelledby="calib-title">
      <h2 id="calib-title" className="text-sm font-medium text-ink-2">
        Calibration en direct — annoncé vs réalisé ({data?.n ?? 0} prédiction{(data?.n ?? 0) > 1 ? 's' : ''} résolue{(data?.n ?? 0) > 1 ? 's' : ''})
      </h2>
      {pts.length === 0 ? (
        <p className="mt-6 text-sm text-ink-2">Aucune prédiction résolue pour l'instant : la courbe se remplit 4 h après chaque prévision.</p>
      ) : (
        <div className="relative mt-3">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-md" role="img"
            aria-label="Courbe de calibration : fréquence observée selon la probabilité annoncée">
            {ticks.map((t) => (
              <g key={t}>
                <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} stroke="var(--grid)" strokeWidth={1} />
                <text x={M.l - 6} y={y(t) + 3} fontSize="10" textAnchor="end" fill="var(--ink-2)" className="tabular">{fmt.pct(t)}</text>
                <text x={x(t)} y={H - M.b + 14} fontSize="10" textAnchor="middle" fill="var(--ink-2)" className="tabular">{fmt.pct(t)}</text>
              </g>
            ))}
            <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="var(--muted-mark)" strokeWidth={1.5} strokeDasharray="4 4" />
            <text x={x(0.98)} y={y(0.98) + 14} fontSize="10" textAnchor="end" fill="var(--ink-2)">calibration parfaite</text>
            <text x={(x(0) + x(1)) / 2} y={H - 4} fontSize="10" textAnchor="middle" fill="var(--ink-2)">Probabilité annoncée</text>
            <text transform={`translate(10 ${(y(0) + y(1)) / 2}) rotate(-90)`} fontSize="10" textAnchor="middle" fill="var(--ink-2)">Fréquence observée</text>
            {pts.map((b, i) => (
              <g key={b.bin_low} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                <circle cx={x(b.p_mean!)} cy={y(b.observed!)} r={14} fill="transparent" />
                <circle cx={x(b.p_mean!)} cy={y(b.observed!)} r={6} fill="var(--series)" stroke="var(--surface)" strokeWidth={2} />
                <text x={x(b.p_mean!) + 9} y={y(b.observed!) - 8} fontSize="10" fill="var(--ink-2)" className="tabular">n={b.n}</text>
              </g>
            ))}
          </svg>
          {hover != null && (
            <div className="pointer-events-none absolute rounded-md border border-line bg-surface px-3 py-2 text-xs shadow-sm"
              style={{ left: `${(x(pts[hover].p_mean!) / W) * 100}%`, top: `${(y(pts[hover].observed!) / H) * 100}%`, transform: 'translate(-50%, -120%)' }}>
              <div className="tabular">Annoncé ≈ {fmt.pct(pts[hover].p_mean)}</div>
              <div className="tabular">Observé : {fmt.pct(pts[hover].observed)}</div>
              <div className="tabular text-ink-2">{pts[hover].n} prédiction(s)</div>
            </div>
          )}
        </div>
      )}
      <p className="mt-3 text-xs text-ink-2">⚠️ {data?.warning ?? 'Tant que n est faible, ne rien conclure.'}</p>
      <details className="mt-3 text-sm">
        <summary className="cursor-pointer text-ink-2">Voir le tableau</summary>
        <table className="tabular mt-2 w-full text-left">
          <thead className="text-ink-2"><tr><th className="py-1">Classe annoncée</th><th>Moyenne annoncée</th><th>Observé</th><th>n</th></tr></thead>
          <tbody>
            {(data?.bins ?? []).map((b) => (
              <tr key={b.bin_low} className="border-t border-line">
                <td className="py-1">{fmt.pct(b.bin_low)} – {fmt.pct(b.bin_high)}</td>
                <td>{fmt.pct(b.p_mean)}</td><td>{fmt.pct(b.observed)}</td><td>{b.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  )
}
