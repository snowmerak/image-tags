from __future__ import annotations

import contextlib
import io
from typing import Any

from flask import Flask, jsonify, render_template, request

from build_searchable_tags import ChatGenerator, TagIndex
from config import DEFAULT_CONFIG
from main import (
    build_chat_messages,
    clean_tag_list,
    fallback_tag_list,
    format_candidates,
    merge_candidates,
    rewrite_search_query,
)


app = Flask(__name__)

_index: TagIndex | None = None
_chat: ChatGenerator | None = None


def get_index() -> TagIndex:
    global _index
    if _index is None:
        _index = TagIndex(config=DEFAULT_CONFIG)
    return _index


def get_chat() -> ChatGenerator:
    global _chat
    if _chat is None:
        _chat = ChatGenerator(config=DEFAULT_CONFIG)
    return _chat


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.post("/api/synthesize")
def synthesize() -> Any:
    payload = request.get_json(force=True)
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Prompt is required."}), 400

    semantic_k = int(payload.get("semantic_k") or 40)
    keyword_k = int(payload.get("keyword_k") or 40)
    candidate_limit = int(payload.get("candidate_limit") or 60)
    min_count = int(payload.get("min_count") or 0)
    max_tokens = int(payload.get("max_tokens") or 65536)
    rewrite_tokens = int(payload.get("rewrite_tokens") or 65536)
    target_count = payload.get("target_count")
    target_count = int(target_count) if target_count not in (None, "") else None
    use_rewrite = bool(payload.get("use_rewrite", True))

    logs = []

    def log(message: str) -> None:
        logs.append(message)

    index_client = get_index()
    chat = get_chat()

    search_query = prompt
    if use_rewrite:
        log("Rewriting prompt for tag search...")
        with contextlib.redirect_stdout(io.StringIO()):
            search_query = rewrite_search_query(
                prompt,
                chat,
                max_tokens=rewrite_tokens,
                stream=False,
            )
        log(f"Search query: {search_query}")

    log("Running semantic search...")
    semantic_results = index_client.search(
        search_query,
        mode="semantic",
        top_k=semantic_k,
        min_count=min_count,
    )

    log("Running keyword search...")
    keyword_results = index_client.search(
        search_query,
        mode="keyword",
        top_k=keyword_k,
        min_count=min_count,
    )

    candidates = merge_candidates(
        semantic_results,
        keyword_results,
        limit=candidate_limit,
    )
    log(f"Merged candidates: {len(candidates)}")

    messages = build_chat_messages(
        prompt,
        candidates,
        target_count=target_count,
    )
    log("Synthesizing final tags...")
    generated = chat.generate(messages, max_tokens=max_tokens).strip()
    final_tags = clean_tag_list(generated, candidates, target_count)
    used_fallback = False
    if not final_tags:
        final_tags = fallback_tag_list(candidates, target_count)
        used_fallback = True

    return jsonify(
        {
            "prompt": prompt,
            "search_query": search_query,
            "generated": final_tags,
            "raw_generated": generated,
            "used_fallback": used_fallback,
            "candidate_text": format_candidates(candidates),
            "candidates": candidates,
            "logs": logs,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
