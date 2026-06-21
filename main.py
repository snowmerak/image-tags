import argparse
import json
from typing import Any

from build_searchable_tags import ChatGenerator, TagIndex
from config import DEFAULT_CONFIG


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
        source_bonus = 0.2 if len(set(item["sources"])) > 1 else 0.0
        item["combined_score"] = (
            max(item["semantic_score"], item["keyword_score"])
            + item["rank_score"]
            + source_bonus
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
    target_count: int,
) -> list[dict[str, str]]:
    candidate_text = format_candidates(candidates)
    return [
        {
            "role": "system",
            "content": (
                "You synthesize Danbooru prompt tags from search candidates. "
                "Use valid Danbooru-style tags with underscores. Prefer tags from "
                "the candidate list. Remove duplicates and weakly related tags. "
                "Return only a comma-separated tag list, with no explanation."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Image description:\n{prompt}\n\n"
                f"Target tag count: about {target_count}\n\n"
                f"Candidate tags:\n{candidate_text}\n\n"
                "Create the final tag list."
            ),
        },
    ]


def synthesize_tags(
    prompt: str,
    index: TagIndex,
    chat: ChatGenerator,
    semantic_k: int,
    keyword_k: int,
    candidate_limit: int,
    target_count: int,
    min_count: int,
    temperature: float,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], str]:
    semantic_results = index.search(
        prompt,
        mode="semantic",
        top_k=semantic_k,
        min_count=min_count,
    )
    keyword_results = index.search(
        prompt,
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
        temperature=temperature,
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
    parser.add_argument("--target-count", type=int, default=30)
    parser.add_argument("--min-count", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--show-candidates", action="store_true")
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt or input("Image description: ").strip()
    if not prompt:
        raise SystemExit("Prompt is required.")

    index = TagIndex(config=DEFAULT_CONFIG)
    chat = ChatGenerator(config=DEFAULT_CONFIG)

    semantic_results = index.search(
        prompt,
        mode="semantic",
        top_k=args.semantic_k,
        min_count=args.min_count,
    )
    keyword_results = index.search(
        prompt,
        mode="keyword",
        top_k=args.keyword_k,
        min_count=args.min_count,
    )
    candidates = merge_candidates(
        semantic_results,
        keyword_results,
        limit=args.candidate_limit,
    )

    generated = ""
    if not args.candidates_only:
        messages = build_chat_messages(
            prompt,
            candidates,
            target_count=args.target_count,
        )
        generated = chat.generate(
            messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        ).strip()

    if args.as_json:
        print(json.dumps(
            {
                "prompt": prompt,
                "generated": generated,
                "candidates": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    if args.show_candidates or args.candidates_only:
        print("\nCandidates:")
        print(format_candidates(candidates))

    if generated:
        print("\nGenerated tags:")
        print(generated)


if __name__ == "__main__":
    main()
