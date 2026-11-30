# Well-data assistant: notes for Claude

A question-answering assistant over Oklahoma water-well records (public OWRB data), plus a
yield model it will call as a tool. Yannik is building it to learn ML/AI engineering, so
the goal is that he understands and can explain every part.

## Working agreement

- **Yannik writes the model code.** Anything marked "YOUR TURN" (`NeighborShare` and
  `make_logistic` in `src/welldata/yield_models.py`, and their tests) is his to write.
  Give hints, explain concepts, point to docs and review his code, but don't write those
  implementations unless he explicitly asks. Infrastructure (data loading, splits,
  evaluation harness, assistant code) can be written by Claude, test first.
- Test first: write or update the failing test, see it fail, then implement.
- Explain briefly why, not just what. Keep answers short and plain.
- Yannik pastes terminal output into zsh: give command blocks without `#` comments.

## Commands

```
make db
make test
.venv/bin/python -m welldata.yield_eval
.venv/bin/python -m welldata.check_evalset
.venv/bin/python -m welldata.run_eval --system assistant --split dev_hard
```

- `make db` starts PostGIS in Docker (port 5433). Without it, the 33 database tests skip.
- `.env` holds `WELL_DATA_DIR` and `ANTHROPIC_API_KEY`. Never print, echo or commit it.
- LLM calls cost money (cents per run); say so before running them. Responses are cached
  in `.cache/llm`.

## Rules that must not be broken

- Owner names and addresses never enter the repo, database, fixtures, CI, logs or answers.
- Describe the data source only as public OWRB records. Don't name any company or person
  connected to the data in the repo, commits or docs.
- The data lives outside the repo (`WELL_DATA_DIR`). Never commit data, `results/`,
  `.cache/`, CSVs, spreadsheets or saved reports.
- `evals/questions_test.jsonl` is frozen (checksum in a test). Don't edit it or run the
  `test` split except at milestones; tune only on the dev splits.
- Drillers' comments can mention people; don't quote them in committed docs.

## Layout

| Path | What |
|---|---|
| `src/welldata/sources.py`, `quality.py`, `load.py`, `db.py` | Read the records, pandera checks, load PostGIS |
| `src/welldata/reports.py`, `extract_reports.py` | Parse saved well reports |
| `src/welldata/tools.py` | SQL query tools the assistant calls |
| `src/welldata/gold.py`, `evalset.py`, `hard_questions.py`, `check_evalset.py` | Gold answers (pandas, independent of SQL), question sets, tools-vs-gold check |
| `src/welldata/answers.py`, `scoring.py`, `rescore.py` | Structured answer format and the deterministic grader |
| `src/welldata/llm.py`, `agent.py`, `systems.py`, `run_eval.py` | Anthropic provider with cache, tool loop, three systems, eval runner |
| `src/welldata/faithfulness.py` | Sentence-level LLM judge for record explanations, blind hand-label export, kappa |
| `src/welldata/yield_data.py`, `yield_models.py`, `yield_eval.py` | Yield model: dataset and splits, models, evaluation |
| `evals/`, `docs/` | Question sets with README; task docs (`docs/yield-model.md`) |

## Where things stand (Nov 29, 2026)

- Assistant (Claude Haiku with tools), tuned on dev: 100% on the reworded dev set, 90% on
  the hard set; open issue: it fixes swapped coordinates silently. Details in README.
- Yield model: harness committed with a base-rate model. Next: Yannik does task 1
  (neighbor share) from `docs/yield-model.md`, then task 2 (logistic regression) and the
  write-up in `docs/yield-model-notes.md`; then LightGBM.
- Also open: Yannik hand-labels the judge's sentences (`results/labels_*.csv`) to measure
  judge agreement; rebuild the frozen test set at about 100 questions before reporting
  test results.
