# Text-Mining-732A81-Project

## Structure

```
.
├── data/
│   ├── raw/          downloads, kept as they arrived
│   ├── interim/      parsed tables, rebuilt on request
│   └── cache/        slow results, named after a hash of their inputs
├── notebooks/        the pipeline, from download to shift, run in order
├── utils/            helper modules the notebooks import
├── paper/            the paper, its figures and tables, and the script that builds them
└── results/          figures and tables produced by the notebooks
```

`data/` is ignored by git. `paper/make_paper_assets.py` rebuilds the figures and tables in `paper/` from the results.
