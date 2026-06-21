#!/usr/bin/env python3
"""
build_searchable_tags.py

Danbooru 태그 ~20만 개를 하나로 합치고,
LM Studio (text-embedding-qwen3-embedding-0.6b) 로 임베딩을 미리 생성해서
문장 검색도 잘 되는 semantic 태그 검색기를 만듭니다.

기본 동작은 semantic 검색입니다.

사용법 (uv 권장):
    # 임베딩 한 번만 생성 (필수)
    uv run python build_searchable_tags.py --build-embeddings

    # 사용
    uv run python -c '
    from build_searchable_tags import TagIndex
    idx = TagIndex()
    tags = idx.to_tags( idx.search("교복 입은 소녀가 미소짓는다") )
    print(tags)
    '
"""

import csv
import argparse
import os
import re
import sys
from collections import defaultdict
from dataclasses import replace
from glob import glob
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

import numpy as np

from config import AppConfig, DEFAULT_CONFIG, OpenAIEndpointConfig

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # semantic search requires it


def iter_csv_rows(path: str):
    """헤더 유무를 자동 감지하며 한 줄씩 yield"""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if not first:
            return

        # 헤더 감지
        if first[0].lower() == "tag":
            pass  # 헤더 스킵
        else:
            # 첫 줄이 데이터임
            if len(first) >= 4:
                yield first

        for row in reader:
            if len(row) >= 4:
                yield row


def parse_aliases(alias_field: str) -> List[str]:
    """alias 필드를 파싱해서 중복 제거된 리스트로 반환"""
    if not alias_field:
        return []
    seen = set()
    result = []
    for a in alias_field.split(","):
        a = a.strip()
        if a and a not in seen:
            seen.add(a)
            result.append(a)
    return result


def merge_all_sources(csv_files: List[str]) -> Dict[str, dict]:
    """
    모든 소스에서 태그를 수집해서 병합.
    - count는 최대값 사용
    - category는 count가 가장 컸던 소스의 값 사용
    - aliases는 모든 소스에서 union
    """
    tags: Dict[str, dict] = defaultdict(lambda: {
        "count": 0,
        "category": 0,
        "aliases": set()
    })

    total_rows = 0

    for path in csv_files:
        print(f"[LOAD] {Path(path).name}")
        rows_in_file = 0
        for row in iter_csv_rows(path):
            tag, cat_str, count_str, alias_str = row[0], row[1], row[2], row[3]

            try:
                count = int(count_str)
            except ValueError:
                count = 0

            aliases = parse_aliases(alias_str)

            entry = tags[tag]
            # 더 높은 count가 나오면 category도 갱신
            if count > entry["count"]:
                entry["count"] = count
                try:
                    entry["category"] = int(cat_str)
                except ValueError:
                    pass

            # alias는 항상 union
            entry["aliases"].update(aliases)

            rows_in_file += 1
            total_rows += 1

            if rows_in_file % 50000 == 0:
                print(f"  ... {rows_in_file:,} rows processed")

        print(f"  -> {rows_in_file:,} rows from this file")

    print(f"\n[MERGE] 총 {total_rows:,} 행 처리, 고유 태그 {len(tags):,}개")
    return tags


def build_search_text(tag: str, aliases: Set[str]) -> str:
    """검색에 사용할 단일 문자열 생성 (keyword + embedding 대상)"""
    parts = [tag]

    for a in aliases:
        if a.lower() == tag.lower():
            continue
        parts.append(a)
        # school_uniform 과 "school uniform" 모두 검색되게 하기 위해 변형 추가
        if "_" in a:
            parts.append(a.replace("_", " "))
        elif " " in a:
            parts.append(a.replace(" ", "_"))

    # tag 자체의 변형도 추가
    if "_" in tag:
        parts.append(tag.replace("_", " "))
    elif " " in tag:
        parts.append(tag.replace(" ", "_"))

    # 중복 제거하면서 순서 유지
    seen = set()
    unique = []
    for p in parts:
        if p.lower() not in seen:
            seen.add(p.lower())
            unique.append(p)
    return " ".join(unique)


def write_unified(tags: Dict[str, dict], output_path: str, min_count: int = 0):
    """병합된 데이터를 검색 친화적 CSV로 저장"""
    # count 기준 내림차순 정렬
    sorted_items = sorted(
        tags.items(),
        key=lambda kv: kv[1]["count"],
        reverse=True
    )

    rows_written = 0
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "category", "count", "aliases", "num_aliases", "search_text"])

        for tag, data in sorted_items:
            if data["count"] < min_count:
                continue

            aliases = sorted(data["aliases"])  # 정렬해서 일관성 확보
            # tag 자신을 aliases에서 빼는 건 build_search_text에서 처리했음
            aliases_str = " | ".join(aliases) if aliases else ""
            search_text = build_search_text(tag, data["aliases"])

            writer.writerow([
                tag,
                data["category"],
                data["count"],
                aliases_str,
                len(aliases),
                search_text
            ])
            rows_written += 1

    print(f"\n[SAVE] {output_path} 에 {rows_written:,}개 태그 저장 완료 (min_count={min_count})")


def load_unified(path: str = "tags_unified.csv"):
    """생성된 CSV를 간단히 로드"""
    import csv
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["count"] = int(row["count"])
            row["category"] = int(row["category"])
            row["num_aliases"] = int(row["num_aliases"])
            row["aliases_list"] = [a.strip() for a in row["aliases"].split("|") if a.strip()] if row["aliases"] else []
            rows.append(row)
    return rows


# ======================
# 검색 함수들
# ======================

def keyword_search(tags: List[dict], query: str, limit: int = 30) -> List[dict]:
    """
    키워드 검색 (개선 버전)
    - 대소문자 무시
    - school uniform 과 school_uniform 모두 매칭
    - 여러 단어는 AND 조건 (모두 포함되어야 함)
    """
    q = query.lower().strip().replace("_", " ")
    if not q:
        return []

    q_tokens = [t for t in q.split() if t]

    results = []
    for row in tags:
        text = row["search_text"].lower().replace("_", " ")

        # 모든 토큰이 들어있는지 확인 (AND)
        if not all(tok in text for tok in q_tokens):
            continue

        # 점수 계산
        tag_lower = row["tag"].lower()
        if q == tag_lower or q == tag_lower.replace("_", " "):
            score = 100
        elif any(tok == tag_lower or tok == tag_lower.replace("_", " ") for tok in q_tokens):
            score = 85
        elif q in tag_lower or q in tag_lower.replace("_", " "):
            score = 70
        else:
            score = 50 + (10 if len(q_tokens) > 1 else 0)

        results.append((score, row["count"], row))

    # 점수 → count 순으로 정렬
    results.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [r[2] for r in results[:limit]]


# =====================================================================
# LM Studio 기반 TagIndex (실제 사용을 위한 메인 API)
# =====================================================================

class TagIndex:
    """
    LM Studio + text-embedding-qwen3-embedding-0.6b 기반 Danbooru 태그 검색기.

    기본적으로 semantic 검색을 사용합니다.
    문장 형태의 쿼리도 임베딩으로 의미적으로 매칭합니다.

    사용 예:
        from build_searchable_tags import TagIndex

        idx = TagIndex()   # tags_embeddings.npy 가 있어야 함

        # 문장으로 검색 (기본 = semantic)
        results = idx.search("교복 입은 소녀가 수줍게 웃고 있다")
        tags = idx.to_tags(results)   # 프롬프트에 바로 넣을 태그 리스트

        # 필요할 때 keyword
        tags = idx.to_tags( idx.search("cat ears long hair", mode="keyword") )
    """

    DEFAULT_LMSTUDIO_URL = DEFAULT_CONFIG.embedding.base_url
    DEFAULT_EMBED_MODEL = DEFAULT_CONFIG.embedding.model
    DEFAULT_CSV = "tags_unified.csv"
    DEFAULT_EMB_FILE = "tags_embeddings.npy"

    def __init__(
        self,
        csv_path: str = DEFAULT_CSV,
        embeddings_path: Optional[str] = None,
        lmstudio_url: Optional[str] = None,
        embed_model: Optional[str] = None,
        load_embeddings: bool = True,
        config: AppConfig = DEFAULT_CONFIG,
        embedding_config: Optional[OpenAIEndpointConfig] = None,
    ):
        endpoint = embedding_config or config.embedding
        if lmstudio_url is not None:
            endpoint = replace(endpoint, base_url=lmstudio_url)
        if embed_model is not None:
            endpoint = replace(endpoint, model=embed_model)

        self.csv_path = csv_path
        self.embeddings_path = embeddings_path or self.DEFAULT_EMB_FILE
        self.embedding_config = endpoint
        self.lmstudio_url = endpoint.base_url
        self.embed_model = endpoint.model

        print(f"[TagIndex] 태그 로딩: {csv_path}")
        self.tags: List[dict] = load_unified(csv_path)
        print(f"[TagIndex] {len(self.tags):,}개 태그 로드 완료")

        self.embeddings: Optional[np.ndarray] = None
        if load_embeddings and os.path.exists(self.embeddings_path):
            print(f"[TagIndex] 임베딩 로드: {self.embeddings_path}")
            embs = np.load(self.embeddings_path)
            if len(embs) == len(self.tags):
                self.embeddings = embs
            elif len(embs) < len(self.tags):
                print(f"[알림] 부분 임베딩 사용 (상위 {len(embs):,}개 태그)")
                self.tags = self.tags[:len(embs)]
                self.embeddings = embs
            else:
                print("[경고] 임베딩이 태그보다 많습니다. 다시 빌드하세요.")
                self.embeddings = None

        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if OpenAI is None:
            raise RuntimeError("openai 패키지가 필요합니다: pip install openai")
        if self._client is None:
            self._client = OpenAI(
                base_url=self.embedding_config.base_url,
                api_key=self.embedding_config.api_key,
                timeout=self.embedding_config.timeout_seconds,
            )
        return self._client

    def embed(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """LM Studio로 텍스트를 임베딩"""
        client = self._get_client()
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                resp = client.embeddings.create(model=self.embed_model, input=batch)
                vecs = [d.embedding for d in resp.data]
                all_embeddings.extend(vecs)
            except Exception as e:
                print(f"[임베딩 오류] {e}")
                raise

            if (i // batch_size) % 5 == 0:
                print(f"  ... {min(i + batch_size, len(texts)):,}/{len(texts):,} embedded")

        return np.array(all_embeddings, dtype=np.float32)

    def build_embeddings(self, force: bool = False):
        """모든 search_text에 대해 임베딩을 미리 계산해서 저장"""
        if self.embeddings is not None and not force:
            print("[build_embeddings] 이미 임베딩이 존재합니다. --force 를 사용하세요.")
            return

        print("[build_embeddings] search_text 임베딩 계산 시작...")
        texts = [t["search_text"] for t in self.tags]
        self.embeddings = self.embed(texts, batch_size=64)

        np.save(self.embeddings_path, self.embeddings)
        print(f"[build_embeddings] 저장 완료: {self.embeddings_path} "
              f"(shape={self.embeddings.shape})")

    def keyword_search(
        self,
        query: str,
        top_k: int = 30,
        min_count: int = 0,
    ) -> List[dict]:
        """
        키워드 기반 검색 (LM Studio 불필요, 빠름)

        - 짧은 키워드: 정확 매칭 위주 (school uniform)
        - 문장/긴 설명: 토큰 overlap 비율로 매칭 (의미가 일부만 맞아도 결과 나옴)
        """
        q = query.lower().strip().replace("_", " ")
        if not q:
            return []

        # 간단한 불용어 제거 (문장 검색 시 도움이 됨)
        stop_words = {
            "a", "an", "the", "and", "or", "with", "in", "on", "of", "to", "for",
            "is", "are", "was", "be", "been", "being",
            "입은", "입고", "하고", "있는", "있다", "하는", "한", "가", "을", "를", "이", "가"
        }
        q_tokens = [t for t in q.split() if t and t not in stop_words and len(t) > 1]

        if not q_tokens:
            q_tokens = [t for t in q.split() if t]  # fallback

        scored = []
        for row in self.tags:
            if row["count"] < min_count:
                continue

            text = row["search_text"].lower().replace("_", " ")

            # overlap 비율 계산 (문장 검색 지원)
            matched = sum(1 for tok in q_tokens if tok in text)
            if matched == 0:
                continue

            overlap = matched / len(q_tokens)

            tag_l = row["tag"].lower()

            # 보너스 점수
            if q == tag_l or q == tag_l.replace("_", " "):
                base = 1.0
            elif any(t == tag_l or t == tag_l.replace("_", " ") for t in q_tokens):
                base = 0.92
            else:
                base = 0.55 + (overlap * 0.40)   # overlap이 높을수록 점수 ↑

            # count 보정 (인기 있는 태그 우선)
            count_boost = min(0.10, (row["count"] / 8_000_000))
            final_score = min(1.0, base + count_boost)

            # 문장인 경우 overlap이 너무 낮으면 패널티
            if len(q_tokens) >= 4 and overlap < 0.25:
                continue

            scored.append((final_score, overlap, row))

        # 점수 > overlap > count 순
        scored.sort(key=lambda x: (x[0], x[1], x[2]["count"]), reverse=True)

        results = []
        for score, _, row in scored[:top_k]:
            r = _normalize_result(row, round(score, 4))
            results.append(r)
        return results

    def semantic_search(
        self,
        query: str,
        top_k: int = 20,
        min_count: int = 0,
    ) -> List[dict]:
        """
        LM Studio의 text-embedding-qwen3-embedding-0.6b 를 이용한 의미 검색.
        미리 build_embeddings() 해둬야 빠릅니다.
        """
        if self.embeddings is None:
            raise RuntimeError(
                "임베딩이 없습니다.\n"
                "  uv run python build_searchable_tags.py --build-embeddings\n"
                "를 먼저 실행하세요. (LM Studio가 실행 중이어야 합니다)"
            )

        # 쿼리만 임베딩 (빠름)
        q_emb = self.embed([query], batch_size=1)[0]
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)

        # 미리 정규화된 벡터로 가정하거나 여기서 정규화
        emb_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        emb_normalized = self.embeddings / emb_norms

        # 코사인 유사도
        sims = np.dot(emb_normalized, q_norm)

        # min_count 필터를 위해 인덱스 필터링
        indices = np.arange(len(self.tags))
        if min_count > 0:
            mask = np.array([t["count"] >= min_count for t in self.tags])
            indices = indices[mask]
            sims = sims[mask]

        # top-k (filtered array 기준)
        top_local = np.argsort(sims)[-top_k:][::-1]

        results = []
        for local_pos in top_local:
            real_idx = indices[local_pos] if min_count > 0 else local_pos
            row = self.tags[real_idx]
            score = float(sims[local_pos])
            r = _normalize_result(row, score)
            results.append(r)

        return results

    def search(
        self,
        query: str,
        mode: str = "semantic",
        top_k: int = 20,
        min_count: int = 0,
    ) -> List[dict]:
        """
        메인 검색 함수 (기본: semantic)

        - mode="semantic": LM Studio embeddings + 코사인 유사도 (권장, 문장 검색에 최적)
        - mode="keyword": 빠른 키워드 검색 (임베딩 불필요)
        """
        mode = mode.lower()
        if mode == "keyword":
            return self.keyword_search(query, top_k=top_k, min_count=min_count)
        else:
            return self.semantic_search(query, top_k=top_k, min_count=min_count)

    def to_tags(self, results: List[dict]) -> List[str]:
        """결과에서 tag만 추출 (프롬프트에 바로 사용)"""
        return [r["tag"] for r in results]


class ChatGenerator:
    """OpenAI-compatible chat client for tag candidate synthesis."""

    def __init__(
        self,
        config: AppConfig = DEFAULT_CONFIG,
        chat_config: Optional[OpenAIEndpointConfig] = None,
    ):
        self.chat_config = chat_config or config.chat
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if OpenAI is None:
            raise RuntimeError("openai 패키지가 필요합니다: pip install openai")
        if self._client is None:
            self._client = OpenAI(
                base_url=self.chat_config.base_url,
                api_key=self.chat_config.api_key,
                timeout=self.chat_config.timeout_seconds,
            )
        return self._client

    def generate(
        self,
        messages: List[dict],
        max_tokens: int = 65536,
    ) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.chat_config.model,
            messages=messages,
            max_tokens=max_tokens,
        )
        message = resp.choices[0].message
        if message.content:
            return message.content

        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            return _extract_tag_list_from_reasoning(reasoning)

        return ""

    def stream_generate(
        self,
        messages: List[dict],
        max_tokens: int = 65536,
        on_reasoning=None,
        on_content=None,
    ) -> str:
        client = self._get_client()
        stream = client.chat.completions.create(
            model=self.chat_config.model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        )

        reasoning_parts = []
        content_parts = []

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_parts.append(reasoning)
                if on_reasoning:
                    on_reasoning(reasoning)

            content = getattr(delta, "content", None)
            if content:
                content_parts.append(content)
                if on_content:
                    on_content(content)

        content = "".join(content_parts).strip()
        if content:
            return content

        reasoning = "".join(reasoning_parts)
        if reasoning:
            return _extract_tag_list_from_reasoning(reasoning)

        return ""


def _extract_tag_list_from_reasoning(reasoning: str) -> str:
    candidates = []

    def is_tag_list(text: str) -> bool:
        tags = [tag.strip() for tag in text.split(",") if tag.strip()]
        if len(tags) < 2:
            return False
        return all(re.fullmatch(r"[A-Za-z0-9_:'!().\-]+", tag) for tag in tags)

    def add_candidate(text: str) -> None:
        text = text.strip("` .")
        if is_tag_list(text):
            candidates.append(text)

    for line in reasoning.splitlines():
        line = line.strip()
        if "," not in line:
            continue

        backtick_matches = re.findall(r"`([^`]+,[^`]+)`", line)
        for match in backtick_matches:
            add_candidate(match)

        cleaned = re.sub(r"^[*\-\s]+", "", line)
        cleaned = re.sub(r"^(final|result|tags|final list|final selection):\s*", "", cleaned, flags=re.I)
        add_candidate(cleaned)

    if not candidates:
        return ""

    return candidates[-1].strip()


def semantic_search(tags: List[dict], query: str, limit: int = 20, **kwargs):
    """하위 호환용 래퍼 (가능하면 TagIndex를 사용하세요)"""
    print("주의: semantic_search는 이제 TagIndex + LM Studio를 권장합니다.")
    print("      idx = TagIndex(); idx.semantic_search(...) 를 사용하세요.")
    return []


def print_results(results: List[dict], show_aliases: int = 3):
    for i, r in enumerate(results, 1):
        aliases = r.get("aliases_list", []) or (r.get("aliases", "").split("|") if r.get("aliases") else [])
        alias_preview = " | ".join(aliases[:show_aliases])
        if len(aliases) > show_aliases:
            alias_preview += " ..."

        sim = f" (score={r.get('score', r.get('similarity', 0)):.3f})" if "score" in r or "similarity" in r else ""
        print(f"{i:2}. {r['tag']:<25} count={r['count']:<8}{sim}")
        if alias_preview:
            print(f"    aliases: {alias_preview}")


def _normalize_result(row: dict, score: float) -> dict:
    """검색 결과를 실제로 쓰기 좋은 형태로 정규화"""
    aliases = row.get("aliases_list", [])
    if not aliases and row.get("aliases"):
        aliases = [a.strip() for a in row["aliases"].split("|") if a.strip()]

    return {
        "tag": row["tag"],
        "score": float(score),
        "count": row["count"],
        "category": row["category"],
        "num_aliases": row.get("num_aliases", len(aliases)),
        "aliases": aliases,
    }


def to_tag_list(results: List[dict]) -> List[str]:
    """검색 결과에서 바로 쓸 수 있는 태그 리스트만 추출"""
    return [r["tag"] for r in results]


def main():
    parser = argparse.ArgumentParser(
        description="Danbooru 태그들을 하나로 합치고 LM Studio 임베딩 검색을 준비"
    )
    parser.add_argument("--output", "-o", default="tags_unified.csv",
                        help="출력 CSV 파일명")
    parser.add_argument("--min-count", type=int, default=0,
                        help="이 count 미만 태그 제외")
    parser.add_argument("--sources", nargs="*", default=None,
                        help="소스 CSV들 (기본: danbooru*.csv)")

    # 임베딩 관련
    parser.add_argument("--build-embeddings", action="store_true",
                        help="LM Studio로 모든 태그의 임베딩을 미리 계산")
    parser.add_argument("--force", action="store_true",
                        help="--build-embeddings 시 강제 재계산")
    parser.add_argument("--lmstudio-url", default=TagIndex.DEFAULT_LMSTUDIO_URL,
                        help="LM Studio OpenAI 호환 주소")
    parser.add_argument("--embed-model", default=TagIndex.DEFAULT_EMBED_MODEL,
                        help="사용할 임베딩 모델 이름")

    args = parser.parse_args()

    # 1. CSV 빌드
    csv_files = args.sources or sorted(glob("danbooru*.csv"))
    if not csv_files:
        print("danbooru*.csv 파일을 찾을 수 없습니다.")
        sys.exit(1)

    print(f"발견된 소스: {len(csv_files)}개")
    for f in csv_files:
        print("  -", f)

    tags_dict = merge_all_sources(csv_files)
    write_unified(tags_dict, args.output, min_count=args.min_count)
    print(f"\n✅ tags_unified.csv 생성 완료")

    # 2. 임베딩 빌드 (요청 시)
    if args.build_embeddings:
        print("\n[LM Studio 임베딩 빌드 모드]")
        idx = TagIndex(
            csv_path=args.output,
            lmstudio_url=args.lmstudio_url,
            embed_model=args.embed_model,
            load_embeddings=not args.force,
        )
        idx.build_embeddings(force=args.force)

    print("\n=== 사용 예시 ===")
    print("uv run python -c '")
    print("from build_searchable_tags import TagIndex")
    print("idx = TagIndex()")
    print("tags = idx.to_tags( idx.search(\"학교 교복 입은 소녀가 미소짓는다\") )")
    print("print(tags)   # 문장 semantic 검색 결과")
    print("'")
    print()
    print("키워드만 쓰고 싶으면: uv run python -c 'idx.search(\"cat ears\", mode=\"keyword\")'")


if __name__ == "__main__":
    main()
