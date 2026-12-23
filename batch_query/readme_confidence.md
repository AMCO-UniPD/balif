# Esperimenti BALIF

Dalla radice del repository, esegui in ordine:

```bash
uv run python -m batch_query.run_paper_experiments
uv run python -m batch_query.plot_paper
uv run python -m batch_query.eval
```

- `batch_query/results/` — risultati NPZ per seed e aggregati.
- `batch_query/figures/paper/` — PDF degli interest score, delle learning curve e del confronto individual vs mean.
- `batch_query/evaluation/` — CSV con LABC per seed, riepilogo e differenze individual − mean.

Se i risultati sono altrove, aggiungi `--results percorso` ai comandi di grafici e valutazione.

## Feedback ripetuti (opzionale)

Di default ogni punto riusa la prima risposta. Con `--resample-feedback` ogni richiesta usa una nuova estrazione, anche nello stesso batch. A parità di seed, le strategie condividono la sequenza di risposte di ogni punto.

```bash
uv run python -m batch_query.run_paper_experiments --resample-feedback --feedback-repetitions 3
uv run python -m batch_query.plot_paper --results batch_query/results_resampled --out batch_query/figures/resampled
uv run python -m batch_query.eval --results batch_query/results_resampled --out batch_query/evaluation_resampled
```

Con accuratezza inferiore a 1 la label può cambiare. In `individual` varia anche la confidence. In `mean` e `unit` il peso resta fisso.

## Benchmark dei tempi (opzionale)

```bash
uv run python -m batch_query.run_paper_experiments --feedback-repetitions 1 --feedback-modes mean --expert-accuracies 1 --n-jobs 1 --timings-csv timings.csv
```

Il benchmark scrive solo i tempi di selezione. Usa un nome CSV nuovo a ogni esecuzione.

