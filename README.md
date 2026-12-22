# Public-sector AI evidence

A pipeline for checking what public-sector AI tools have actually been shown to
save. For each row of a sheet of deployments and trials, it reads the listed
source and asks Claude Haiku for one structured finding.

## Results

[`results/enriched.csv`](results/enriched.csv) covers 1,666 deployments and
trials, run on 22 December 2026.

| Outcome | Rows |
|---|---|
| `result`: an outcome with its quote found in the source | 261 |
| `stopped`: the tool was stopped or paused | 15 |
| `no_result`: source read, no actual result for that tool | 1,015 |
| `no_source_text`: source blocked, missing or unreadable | 367 |
| `unconfirmed`: the quote check failed, so the claim was blanked | 8 |

Of the 276 rows with an outcome, 39 have a standalone figure for staff time
saved: 14 a percentage of task time and 26 an amount of time (one has both).
None has a confirmed percentage of working time.

Read these with care:

- The extraction was done by a language model. Quotes were checked by code, but
  the interpretation of every row was not reviewed by a person.
- Most evidence is low strength, such as self-reports and case studies. Some
  figures are the organisation's own estimates.
- Some rows describe the same project, so do not add or average them without
  removing duplicates.
- `no_source_text` means the source was not read, not that no evidence exists.
- `sheet_*` columns hold what the input sheet said before this run. They are
  for comparison and are not confirmed by it.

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
3. Save the sheet as `sheet.csv`. The full input sheet is not included; `load_rows` in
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
