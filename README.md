# image-tags

Danbooru 태그 데이터를 정리하고, **문장으로 검색**할 수 있는 semantic 태그 검색 도구입니다.

LM Studio에 올라간 `text-embedding-qwen3-embedding-0.6b` 모델을 사용해 임베딩을 생성합니다.

## 특징

- 4개의 원본 Danbooru CSV를 하나로 병합 (`tags_unified.csv`)
- `search_text` 컬럼으로 태그 + 다국어 alias를 결합
- LM Studio 기반 semantic 검색 (문장 입력 가능)
- 키워드 검색도 지원
- 검색 결과는 바로 프롬프트에 사용할 수 있는 태그 리스트로 변환 가능

## 요구사항

- Python 3.10+
- LM Studio 실행 중 + `text-embedding-qwen3-embedding-0.6b` 모델 로드
- `openai` 패키지 (자동 설치 권장)

## 설치

```bash
pip install openai numpy
```

## 사용법

### 1. 임베딩 생성 (필수, 한 번만)

```bash
python build_searchable_tags.py --build-embeddings
```

현재 저장소에는 상위 20,000개 인기 태그에 대한 `tags_embeddings.npy` 가 포함되어 있습니다.
(더 많은 태그가 필요하면 직접 full build 실행)

### 2. 검색 사용

```python
from build_searchable_tags import TagIndex

idx = TagIndex()

# 문장으로 semantic 검색 (기본)
results = idx.search("교복 입은 소녀가 긴 머리로 수줍게 웃고 있다")
tags = idx.to_tags(results)
print(tags)

# 키워드 검색
tags = idx.to_tags(idx.search("cat ears long hair", mode="keyword"))
```

## 예시 결과 (문장 검색)

```python
idx.search("학교 교복을 입고 미소짓는 소녀")
# ['school_uniform', 'serafuku', 'smile', 'long_hair', 'blush', ...]
```

## 파일 설명

| 파일                    | 설명                              |
|-------------------------|-----------------------------------|
| `tags_unified.csv`      | 병합된 태그 데이터 (tag, count, aliases, search_text) |
| `tags_embeddings.npy`   | pre-computed embeddings (semantic용) |
| `build_searchable_tags.py` | 메인 스크립트 + TagIndex 클래스 |

## Git

`tags_embeddings.npy` 는 용량이 크기 때문에 `.gitignore` 처리했습니다.
처음 clone 한 후 반드시 `--build-embeddings` 를 실행하세요.

## License

개인/연구 용도.
