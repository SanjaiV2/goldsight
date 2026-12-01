# Interface du radar de volatilité (React + TypeScript + Vite + Tailwind)

```bash
npm install
npm run dev     # http://localhost:5173 — relaie /api vers FastAPI (http://127.0.0.1:8000)
npm run build   # produit dist/, servi par FastAPI (goldsight-radar) ou par l'image Docker
npm run lint
```

Composants : jauge de probabilité (`Gauge`), clôtures H1 (`PriceChart`, Lightweight Charts),
calibration en direct (`CalibrationChart`), journal (`JournalTable`), test 7 jours et bilan
verrouillé (`TestPanel`). Une seule teinte (bleu) pour les données, pas de rouge/vert sur
la probabilité : la prévision porte sur l'ampleur, pas sur la direction.
