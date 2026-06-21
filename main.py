import argparse
import json
import re
import sys
from typing import Any

from build_searchable_tags import ChatGenerator, TagIndex
from config import DEFAULT_CONFIG


BASE_TAG_ALLOWLIST = {
    "1girl",
    "solo",
    "school_uniform",
    "schoolgirl",
    "serafuku",
    "sailor_collar",
    "pleated_skirt",
    "skirt",
    "long_hair",
    "smile",
    "black_hair",
    "brown_hair",
    "blush",
    "looking_at_viewer",
}


def is_over_specific_tag(tag: str) -> bool:
    if tag in BASE_TAG_ALLOWLIST:
        return False
    over_specific_markers = (
        "_high_school_uniform",
        "_school_uniform",
        "_girls_high_school_uniform",
        "_private_high_school_uniform",
        "_middle_school_uniform",
        "_uniform_(",
    )
    return any(marker in tag for marker in over_specific_markers)


def clean_tag_list(text: str, candidates: list[dict[str, Any]], limit: int | None) -> str:
    cleaned = []
    seen = set()

    for raw in text.replace("\n", ",").split(","):
        tag = raw.strip().strip("` .")
        if not tag or tag in seen:
            continue
        if not is_valid_tag(tag):
            continue
        if is_over_specific_tag(tag):
            continue
        cleaned.append(tag)
        seen.add(tag)
        if limit is not None and len(cleaned) >= limit:
            break

    return ", ".join(cleaned)


def is_valid_tag(tag: str) -> bool:
    return bool(tag) and bool(re.fullmatch(r"[A-Za-z0-9_:'!().\-]+", tag))


def fallback_tag_list(candidates: list[dict[str, Any]], limit: int | None) -> str:
    tags = [
        item["tag"]
        for item in candidates
        if not is_over_specific_tag(item["tag"])
    ]
    if limit is not None:
        tags = tags[:limit]
    return ", ".join(tags)


def merge_candidates(
    semantic_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}

    def add_results(results: list[dict[str, Any]], source: str) -> None:
        for rank, item in enumerate(results, 1):
            tag = item["tag"]
            score = float(item.get("score", 0.0))
            rank_score = 1.0 / rank

            if tag not in candidates:
                candidates[tag] = {
                    "tag": tag,
                    "count": item.get("count", 0),
                    "category": item.get("category", 0),
                    "aliases": item.get("aliases", []),
                    "sources": [],
                    "semantic_score": 0.0,
                    "keyword_score": 0.0,
                    "rank_score": 0.0,
                }

            candidate = candidates[tag]
            candidate["sources"].append(source)
            candidate[f"{source}_score"] = max(candidate[f"{source}_score"], score)
            candidate["rank_score"] += rank_score

    add_results(semantic_results, "semantic")
    add_results(keyword_results, "keyword")

    merged = list(candidates.values())
    for item in merged:
        if is_over_specific_tag(item["tag"]):
            item["rank_score"] *= 0.15
            item["specificity_penalty"] = 2.0
        else:
            item["specificity_penalty"] = 0.0

        source_bonus = 0.2 if len(set(item["sources"])) > 1 else 0.0
        item["combined_score"] = (
            max(item["semantic_score"], item["keyword_score"])
            + item["rank_score"]
            + source_bonus
            - item["specificity_penalty"]
        )
        item["sources"] = sorted(set(item["sources"]))

    merged.sort(
        key=lambda item: (item["combined_score"], item["count"]),
        reverse=True,
    )
    return merged[:limit]


def format_candidates(candidates: list[dict[str, Any]]) -> str:
    lines = []
    for i, item in enumerate(candidates, 1):
        aliases = ", ".join(item.get("aliases", [])[:4])
        alias_text = f" | aliases: {aliases}" if aliases else ""
        lines.append(
            f"{i}. {item['tag']} | sources: {','.join(item['sources'])} "
            f"| semantic: {item['semantic_score']:.4f} "
            f"| keyword: {item['keyword_score']:.4f} "
            f"| count: {item['count']}{alias_text}"
        )
    return "\n".join(lines)


def build_chat_messages(
    prompt: str,
    candidates: list[dict[str, Any]],
    target_count: int | None,
) -> list[dict[str, str]]:
    candidate_text = format_candidates(candidates)
    target_text = (
        f"Target tag count: at most {target_count}\n\n"
        if target_count is not None
        else ""
    )
    return [
        {
            "role": "system",
            "content": (
                "Do not reason. Output only the final answer. "
                "Create the best possible Danbooru-style image generation tag prompt "
                "for the user's image description. Use concise tags with underscores. "
                "Use the candidate tags as references, not as a mandatory checklist. "
                "Add useful general, composition, appearance, clothing, expression, "
                "and quality tags when they improve image generation. "
                "Avoid character-specific, series-specific, school-specific, and "
                "copyright-specific tags unless the image description names them. "
                "Do not include multiple alternate school uniform variants. "
                "Return only a comma-separated tag list, with no explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Image description:\n{prompt}\n\n"
                f"{target_text}"
                "Useful baseline quality tags may include: masterpiece, best_quality, "
                "highres, absurdres, detailed, detailed_face, detailed_eyes.\n\n"
                f"Candidate search results:\n{candidate_text}\n\n"
                "Create the strongest final image generation tag list."
            ),
        },
    ]


def build_rewrite_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Do not reason. Output only the final answer. "
                "Convert the user's image description into concise English "
                "Danbooru search keywords. Prefer concrete visual terms. "
                "Return only a comma-separated keyword list."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]


def rewrite_search_query(
    prompt: str,
    chat: ChatGenerator,
    max_tokens: int,
    stream: bool = False,
) -> str:
    messages = build_rewrite_messages(prompt)
    if stream:
        printed_reasoning_header = False
        printed_response_header = False

        def print_reasoning(text: str) -> None:
            nonlocal printed_reasoning_header
            if not printed_reasoning_header:
                print("\n[rewrite thinking]")
                printed_reasoning_header = True
            print(text, end="", flush=True)

        def print_content(text: str) -> None:
            nonlocal printed_response_header
            if not printed_response_header:
                if printed_reasoning_header:
                    print()
                print("\n[rewrite response]")
                printed_response_header = True
            print(text, end="", flush=True)

        rewritten = chat.stream_generate(
            messages,
            max_tokens=max_tokens,
            on_reasoning=print_reasoning,
            on_content=print_content,
        ).strip()
        if printed_reasoning_header or printed_response_header:
            print()
    else:
        rewritten = chat.generate(
            messages,
            max_tokens=max_tokens,
        ).strip()

    return rewritten or prompt


def synthesize_tags(
    prompt: str,
    index: TagIndex,
    chat: ChatGenerator,
    semantic_k: int,
    keyword_k: int,
    candidate_limit: int,
    target_count: int | None,
    min_count: int,
    max_tokens: int,
    search_query: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    query = search_query or prompt
    semantic_results = index.search(
        query,
        mode="semantic",
        top_k=semantic_k,
        min_count=min_count,
    )
    keyword_results = index.search(
        query,
        mode="keyword",
        top_k=keyword_k,
        min_count=min_count,
    )
    candidates = merge_candidates(
        semantic_results,
        keyword_results,
        limit=candidate_limit,
    )
    messages = build_chat_messages(prompt, candidates, target_count=target_count)
    generated = chat.generate(
        messages,
        max_tokens=max_tokens,
    )
    return candidates, generated.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search Danbooru tag candidates and synthesize a final tag prompt."
    )
    parser.add_argument("prompt", nargs="?", help="Image description to tag")
    parser.add_argument("--semantic-k", type=int, default=40)
    parser.add_argument("--keyword-k", type=int, default=40)
    parser.add_argument("--candidate-limit", type=int, default=60)
    parser.add_argument("--target-count", type=int, default=None)
    parser.add_argument("--min-count", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--rewrite-tokens", type=int, default=65536)
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--show-candidates", action="store_true")
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args()
    prompt = args.prompt or input("Image description: ").strip()
    if not prompt:
        raise SystemExit("Prompt is required.")

    index = TagIndex(config=DEFAULT_CONFIG)
    chat = ChatGenerator(config=DEFAULT_CONFIG)

    search_query = prompt
    if not args.no_rewrite:
        print(
            "[main] Rewriting input for tag search with chat model "
            f"{chat.chat_config.model}..."
        )
        search_query = rewrite_search_query(
            prompt,
            chat,
            max_tokens=args.rewrite_tokens,
            stream=not args.no_stream,
        )
        print(f"[main] Search query: {search_query}")

    print("[main] Running semantic search...")
    semantic_results = index.search(
        search_query,
        mode="semantic",
        top_k=args.semantic_k,
        min_count=args.min_count,
    )
    print(f"[main] Semantic candidates: {len(semantic_results)}")

    print("[main] Running keyword search...")
    keyword_results = index.search(
        search_query,
        mode="keyword",
        top_k=args.keyword_k,
        min_count=args.min_count,
    )
    print(f"[main] Keyword candidates: {len(keyword_results)}")

    candidates = merge_candidates(
        semantic_results,
        keyword_results,
        limit=args.candidate_limit,
    )
    print(f"[main] Merged candidates: {len(candidates)}")

    generated = ""
    final_tags = ""
    if not args.candidates_only:
        print(
            "[main] Calling chat model "
            f"{chat.chat_config.model} at {chat.chat_config.base_url}..."
        )
        messages = build_chat_messages(
            prompt,
            candidates,
            target_count=args.target_count,
        )
        if args.no_stream:
            generated = chat.generate(
                messages,
                max_tokens=args.max_tokens,
            ).strip()
        else:
            printed_reasoning_header = False
            printed_response_header = False

            def print_reasoning(text: str) -> None:
                nonlocal printed_reasoning_header
                if not printed_reasoning_header:
                    print("\n[thinking]")
                    printed_reasoning_header = True
                print(text, end="", flush=True)

            def print_content(text: str) -> None:
                nonlocal printed_response_header
                if not printed_response_header:
                    if printed_reasoning_header:
                        print()
                    print("\n[response]")
                    printed_response_header = True
                print(text, end="", flush=True)

            generated = chat.stream_generate(
                messages,
                max_tokens=args.max_tokens,
                on_reasoning=print_reasoning,
                on_content=print_content,
            ).strip()
            if printed_reasoning_header or printed_response_header:
                print()
        print(f"[main] Chat response chars: {len(generated)}")
        final_tags = clean_tag_list(generated, candidates, args.target_count)
        if not final_tags:
            final_tags = fallback_tag_list(candidates, args.target_count)

    if args.as_json:
        print(json.dumps(
            {
                "prompt": prompt,
                "search_query": search_query,
                "generated": final_tags or fallback_tag_list(candidates, args.target_count),
                "raw_generated": generated,
                "candidates": candidates,
                "used_fallback": not bool(clean_tag_list(generated, candidates, args.target_count)),
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    if args.show_candidates or args.candidates_only:
        print("\nCandidates:")
        print(format_candidates(candidates))

    if final_tags:
        print("\nGenerated tags:")
        print(final_tags)
    elif not args.candidates_only:
        print("\nGenerated tags:")
        print(fallback_tag_list(candidates, args.target_count))
        print("\n[main] Chat returned an empty response; printed top candidates instead.")


if __name__ == "__main__":
    main()
