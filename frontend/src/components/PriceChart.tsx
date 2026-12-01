import { ColorType, createChart, LineSeries, type IChartApi, type UTCTimestamp } from 'lightweight-charts'
import { useEffect, useRef } from 'react'
import type { Candle } from '../api'

// Une seule série (close) en ligne : pas de chandeliers vert/rouge, qui suggéreraient une
// lecture directionnelle. Info-bulle/réticule fournis par Lightweight Charts.
function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export function PriceChart({ candles }: { candles: Candle[] }) {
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
        localization: { locale: 'fr-FR', priceFormatter: (v: number) => `${v.toFixed(2)} $` },
      })
      const series = chart.addSeries(LineSeries, { color: css('--series'), lineWidth: 2 })
      series.setData(candles.map((c) => ({ time: c.time as UTCTimestamp, value: c.close })))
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
  }, [candles])

  return (
    <section className="flex flex-col rounded-xl border border-line bg-surface p-6" aria-labelledby="chart-title">
      <h2 id="chart-title" className="text-sm font-medium text-ink-2">
        Gold (XAU/USD, bid Dukascopy) — clôtures H1, 5 derniers jours de cotation (axe du temps en UTC)
      </h2>
      <div ref={box} className="mt-3 min-h-72 w-full flex-1" />
    </section>
  )
}
