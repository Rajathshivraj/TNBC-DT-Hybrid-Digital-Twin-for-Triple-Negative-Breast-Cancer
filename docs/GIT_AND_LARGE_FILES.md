# Git: large files and HTTP 408 on push

## What went wrong

Pushing **~1 GB** of data (GEO soft files, legacy CSVs, `old/`, parquet, `.pkl`, figures) often causes **HTTP 408** (timeout) or **RPC failed** on GitHub.

## What we did

1. Added a root **`.gitignore`** so those paths stay local only.
2. Replaced history with a **single small commit** (only source + small CSVs/docs) so the remote never receives the big blobs.
3. Set a larger HTTP buffer (optional):  
   `git config http.postBuffer 524288000`

## If you need the old folder or full data

- Keep **`old/`** on your machine **outside** Git, or archive it separately (zip / cloud).
- **Regenerate** `data/processed/*.parquet` and `outputs/results/best_model.pkl` using the pipeline after clone.

## Force push note

If history was rewritten to drop large files, anyone who cloned the old repo must **re-clone** or reset hard to `origin/main` — do not merge old and new histories.
