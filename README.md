# Public-sector AI evidence

A pipeline for checking what public-sector AI tools have actually been shown to
save. For each row of a sheet of deployments and trials, it reads the listed
source and asks Claude Haiku for one structured finding.

No findings are published here, only the code.

## Rules

- Actual outcomes only: no projections, targets or expected benefits.
- A figure is kept only if its verbatim quote is in the text of the row's own
  source. Otherwise the field is blank and the claim goes in `rejected`.
- `task_pct` (time saved on a task), `work_pct` (share of working time) and
  `time_value` with its unit and basis (such as 26 minutes per person per day)
  are separate. None is ever converted into another.
- `robots.txt` and crawl delays are respected, requests to one site are spaced
  out, and a site that answers 429 or 503 is left alone for the rest of the run.
- There is no web search: only the sources already listed in the sheet are read.

The quote check shows that the words are on the page. It does not show that the
model read them correctly, or that they describe the right tool. Review results
before relying on them.

## Setup

Needs a [Modal](https://modal.com) account and a
[Claude API key](https://platform.claude.com/keys/api-keys).

1. `pip install modal`, then `modal setup`.
2. Create a Modal secret holding `ANTHROPIC_API_KEY`. The name `anthropic` is
   assumed; set `ANTHROPIC_SECRET` when running to use another.
3. Save the sheet as `sheet.csv`. It is not included; `load_rows` in
   `enrich.py` lists the columns it expects.

## Run

    # a few sheet rows
    modal run enrich.py --csv-path sheet.csv --out-path test.csv --work-dir test --only 2,3,4

    # everything, stopping before Haiku spend could pass $10
    modal run enrich.py --csv-path sheet.csv --out-path enriched.csv --work-dir work --max-usd 10

Page text and answers are saved in `--work-dir`. Rerunning with the same folder
and a new `--out-path` picks up where it stopped.

## Registers

Some listed sources are the front page of a register. For the Government of
Canada AI Register and the 2025 US federal AI use case inventory, the pipeline
reads the published data file and gives the model the row's own entry
(`register_entry`), or the eight closest entries when the name does not match
(`register_shortlist`).

## Where data goes

Row number, country, organisation, tool, description and source link go to
Modal. The same details, apart from the row number, go to the Anthropic API with
the page text.
