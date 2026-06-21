# image-tags

Danbooru tag search built around LM Studio embeddings.

The project merges Danbooru tag CSV files into `tags_unified.csv`, builds local embeddings with `text-embedding-qwen3-embedding-0.6b`, and exposes a small Python API for semantic or keyword tag search.

## Requirements

- uv
- Python 3.14+
- LM Studio running with `text-embedding-qwen3-embedding-0.6b` loaded

## Setup

```bash
uv sync
```

Use `uv run` for all commands in this project.

## Build Embeddings

Generate embeddings for all tags:

```bash
uv run python build_searchable_tags.py --build-embeddings --force
```

This creates `tags_embeddings.npy` locally. The file is ignored by Git because it is large.

## Search

Generate a final tag prompt with combined semantic/keyword candidates and chat synthesis:

```bash
uv run python main.py "a school girl with long hair smiling shyly"
```

Semantic search is the default:

```bash
uv run python -c "
from build_searchable_tags import TagIndex

idx = TagIndex()
tags = idx.to_tags(idx.search('a school girl with long hair smiling shyly'))
print(tags)
"
```

Custom endpoints live in `config.py`. Pass an `AppConfig` when you want to override them from code:

```python
from build_searchable_tags import ChatGenerator, TagIndex
from config import DEFAULT_CONFIG

idx = TagIndex(config=DEFAULT_CONFIG)
chat = ChatGenerator(config=DEFAULT_CONFIG)
```

Keyword search is also available:

```bash
uv run python -c "
from build_searchable_tags import TagIndex

idx = TagIndex()
tags = idx.to_tags(idx.search('cat ears long hair', mode='keyword'))
print(tags)
"
```

## Files

- `build_searchable_tags.py`: CSV merge, embedding build, and search API
- `config.py`: embedding and chat endpoint configuration
- `tags_unified.csv`: merged tag index
- `tags_embeddings.npy`: local embedding cache, not committed
- `danbooru_*.csv`, `danbooru_tags.csv`: source tag data

## Git Policy

Commit code, lockfiles, and `tags_unified.csv`.

Do not commit `tags_embeddings.npy`; rebuild it locally when needed.

## License

Personal/research use.
