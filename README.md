# Public-sector AI evidence

A small pipeline for checking what public-sector AI tools have actually been
shown to save. For each row of a sheet of deployments and trials, it reads the
listed source (and, optionally, search results) and asks Claude Haiku for one
structured finding.

**Status: trial stage.** The code is capped at 100 rows, and no findings are
published here yet.

## Rules

- Actual outcomes only: no projections, targets or business cases.
- A figure is kept only if its verbatim quote is on the page it is attributed
  to. Otherwise the field is blank and the claim goes in a `rejected` column.
- Time saved on a task (`task_pct`) and share of the working week (`work_pct`)
  are separate, and minutes or hours are never converted into percentages.
- `robots.txt` is respected. Refusals are logged, not retried or worked around.

The quote check shows that the words are on the page. It does not show that the
model read them correctly, so review results before relying on them.

## Setup

Needs a [Modal](https://modal.com) account and a
[Claude API key](https://platform.claude.com/settings/keys).

1. `pip install modal`, then `modal setup`.
2. Create a Modal secret named `anthropic` containing `ANTHROPIC_API_KEY`.
3. Save the sheet as `sheet.csv`. It is not included here; `load_rows` in
   `enrich_trial.py` lists the columns it expects.

## Run

    # listed sources only
    modal run enrich_trial.py --csv-path sheet.csv --out-path trial_sources.csv --skip-search

    # with self-hosted SearXNG and the GOV.UK search API
    modal run enrich_trial.py --csv-path sheet.csv --out-path trial_search.csv

The 50-row sample is fixed: 10 rows with a recorded percentage, 10 with another
recorded result and 30 with none.

SearXNG passes queries to public search engines. Check that their terms suit
your use before running with search.

## Where data goes

Row details go to Modal. Tool and organisation names go to search engines and
GOV.UK if search is on. Row details and page text go to the Anthropic API.
