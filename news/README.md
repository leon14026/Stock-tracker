# Collected headlines (Harbinger Northwire)

One file per month (`YYYY-MM.csv.gz`): seendate (UTC), ticker, title, source, url.

- `source=gdelt` — history from GDELT's published daily files
  (`python -m stocktracker gdelt-history`). The headline is the URL slug,
  and the ticker is whoever that headline names. Not the search API.
  Weekday Actions fetches only the last few days.
- `source=newswire` / `globenewswire` — live press releases, read on weekdays
  from the wires' own sitemaps. See `stocktracker/news.py`.
