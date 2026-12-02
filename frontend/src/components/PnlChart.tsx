import { ColorType, createChart, LineSeries, LineStyle, type IChartApi, type UTCTimestamp } from 'lightweight-charts'
import { useEffect, useRef } from 'react'

// Courbes de P&L cumulé (en % du nominal). « Ne rien faire » = la ligne 0.
// Couleurs : la règle (net) en couleur principale, tout le reste en gris (contexte).
export interface PnlSeries {
  label: string
  points: { time: number; value: number }[]
  role: 'main' | 'context' | 'band'
}

function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export function PnlChart({ series }: { series: PnlSeries[] }) {
  const box = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)

  useEffect(() => {
    if (!box.current) return
    const build = () => {
      chartRef.current?.remove()
      const chart = createChart(box.current!, {
        autoSize: true,
        layout: {
          background: { type: ColorType.Solid, color: css('--surface') },
          textColor: css('--ink-2'),
          fontFamily: 'system-ui, -apple-system, "Segoe UI", sans-serif',
          attributionLogo: true,
        },
        grid: { vertLines: { visible: false }, horzLines: { color: css('--grid') } },
        rightPriceScale: { borderColor: css('--axis') },
        timeScale: { borderColor: css('--axis'), timeVisible: true, secondsVisible: false },
        localization: { locale: 'fr-FR', priceFormatter: (v: number) => `${v.toFixed(2)} %` },
      })
      let zeroDrawn = false
      for (const s of series) {
        if (s.points.length === 0) continue
        const line = chart.addSeries(LineSeries, {
          color: s.role === 'main' ? css('--series') : css('--muted-mark'),
          lineWidth: s.role === 'main' ? 2 : 1,
          lineStyle: s.role === 'band' ? LineStyle.Dotted : s.role === 'context' ? LineStyle.Dashed : LineStyle.Solid,
          title: s.label,
          priceLineVisible: false,
          lastValueVisible: s.role === 'main',
        })
        line.setData(s.points.map((p) => ({ time: p.time as UTCTimestamp, value: p.value })))
        if (!zeroDrawn) {
          line.createPriceLine({ price: 0, color: css('--axis'), lineWidth: 1, lineStyle: LineStyle.Solid, axisLabelVisible: false, title: 'ne rien faire' })
          zeroDrawn = true
        }
      }
      chart.timeScale().fitContent()
      chartRef.current = chart
    }
    build()
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    mq.addEventListener('change', build)
    return () => {
      mq.removeEventListener('change', build)
      chartRef.current?.remove()
      chartRef.current = null
    }
  }, [series])

  return <div ref={box} className="mt-3 min-h-72 w-full" />
}
