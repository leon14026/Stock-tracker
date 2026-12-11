# Collected headlines (Harbinger Northwire)

One file per month (`YYYY-MM.csv.gz`): seendate (UTC), ticker, title, source, url.

- `source=gdelt` — one-off history from GDELT's published daily files
  (`python -m stocktracker gdelt-history`). The headline is the URL slug.
  Not the search API, and not run from GitHub Actions.
- `source=newswire` / `globenewswire` — live press releases, read on weekdays
  from the wires' own sitemaps. See `stocktracker/news.py`.
