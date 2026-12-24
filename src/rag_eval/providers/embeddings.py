"""Embedding clients for Google Gemini and Jina, with a mandatory SQLite cache.

A single provider is chosen per call so a batch never mixes vector spaces. If
that provider fails and fallback is enabled, the *whole* batch is re-embedded by
the next provider rather than stitched together from two models.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
import numpy as np

from rag_eval.cache.sqlite_cache import SqliteCache, sha256_text
from rag_eval.config import (
    EmbeddingProviderConfig,
    EmbeddingsConfig,
    make_api_key_resolver,
)
from rag_eval.providers.rate_limit import (
    TokenBucket,
    TokenBucketTPM,
    compute_backoff,
    parse_retry_after,
)

# A provider-imposed cooldown longer than this is not worth sleeping through:
# the client fails that provider over to the next one instead of blocking for
# e.g. an hour. The intentional 62s Jina TPM cooldown stays well under it.
_MAX_RETRY_AFTER_S = 120.0

_JINA_TASKS = {
    "RETRIEVAL_DOCUMENT": "retrieval.passage",
    "RETRIEVAL_QUERY": "retrieval.query",
    "SEMANTIC_SIMILARITY": "text-matching",
    "CLASSIFICATION": "classification",
    "CLUSTERING": "clustering",
}


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails or returns unusable data.

    ``retryable=False`` marks deterministic failures — malformed 2xx payloads,
    contract violations, and configuration errors — that a retry of the same
    request cannot cure; the client fails over to the next provider instead of
    burning retry attempts on them.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        # Set when the provider tells us how long to wait (e.g. TPM 429).
        self.retry_after = retry_after


class AllEmbeddingProvidersFailed(EmbeddingError):
    """Raised when no configured embedding provider could serve the request."""


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: np.ndarray
    provider_used: str
    model_used: str
    cache_hits: int
    cache_misses: int


class EmbeddingBackend(Protocol):
    """Minimal seam so tests never need the network."""

    @property
    def max_batch_size(self) -> int:
        """Maximum number of texts per request for this backend."""
        ...

    def embed(
        self,
        texts: Sequence[str],
        *,
        task_type: str | None,
        on_vector: Callable[[int, Sequence[float]], None] | None = None,
    ) -> list[list[float]]: ...


# HTTP statuses the Gemini SDK can raise that will never succeed on retry
# (bad request, auth/permission problems, unknown resource).
_GOOGLE_PERMANENT_CODES = frozenset({400, 401, 403, 404})


def _google_error_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from an SDK exception, if it carries one."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        return value
    return None


def _google_retry_after(exc: BaseException) -> float | None:
    """Parse a ``Retry-After`` hint exposed by the SDK exception, if any."""
    raw = getattr(exc, "retry_after", None)
    if raw is None:
        headers = getattr(exc, "headers", None)
        if headers is None:
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None) if response is not None else None
        if isinstance(headers, Mapping):
            for key, value in headers.items():
                if str(key).lower() == "retry-after":
                    raw = value
                    break
    if raw is None:
        return None
    return parse_retry_after(str(raw))


def _classify_google_error(exc: BaseException) -> tuple[bool, float | None]:
    """Map a ``google-genai`` SDK exception to ``(retryable, retry_after)``.

    Permanent client errors (400/401/403/404) are not retryable; 429 and 5xx
    are transient and carry a ``Retry-After`` hint when the SDK exposes one.
    Anything without an HTTP status is treated as a transport error and retried.
    """
    code = _google_error_code(exc)
    if code is None:
        return True, None
    if code in _GOOGLE_PERMANENT_CODES:
        return False, None
    if code == 429 or code >= 500:
        return True, _google_retry_after(exc)
    return True, None


_VERSION_SEGMENT = re.compile(r"^v\d+(?:alpha|beta)?\d*$")


def _validate_google_base_url(base_url: str | None) -> None:
    """Reject a base URL that already carries an API-version path segment.

    ``google-genai`` builds request URLs as ``{base_url}/{api_version}/{path}``,
    so including ``/v1beta`` here would produce a duplicated version segment
    (for example ``/v1beta/v1/models/...``). Custom proxy path prefixes remain
    allowed; only a trailing version-shaped segment is rejected.
    """
    if not base_url:
        return
    path = urlsplit(base_url).path.rstrip("/")
    if path and _VERSION_SEGMENT.match(path.rsplit("/", 1)[-1]):
        raise EmbeddingError(
            "google embedding base_url must not include an API version segment; "
            f"use the host origin and set api_version instead (got {base_url!r})",
            retryable=False,
        )


class GoogleEmbeddingBackend:
    """Gemini embeddings through the official ``google-genai`` SDK."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dims: int,
        timeout_s: float = 60.0,
        base_url: str | None = None,
        api_version: str | None = "v1beta",
        client: Any | None = None,
    ) -> None:
        _validate_google_base_url(base_url)
        self._api_key = api_key
        self.model = model
        self.dims = dims
        self.timeout_s = timeout_s
        self.base_url = base_url
        self.api_version = api_version or "v1beta"
        self._client = client
        self._owns_client = client is None

    @property
    def max_batch_size(self) -> int:
        # Gemini embeds one text at a time to keep cache keys 1:1.
        return 1

    def close(self) -> None:
        """Close the genai client, but only when this backend created it."""
        if self._owns_client and self._client is not None:
            closer = getattr(self._client, "close", None)
            if callable(closer):
                closer()

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_s * 1000),
                    base_url=self.base_url,
                    api_version=self.api_version,
                ),
            )
        return self._client

    def embed(
        self,
        texts: Sequence[str],
        *,
        task_type: str | None,
        on_vector: Callable[[int, Sequence[float]], None] | None = None,
    ) -> list[list[float]]:
        from google.genai import types

        config_kwargs: dict[str, Any] = {"output_dimensionality": self.dims}
        if task_type:
            config_kwargs["task_type"] = task_type
        config = types.EmbedContentConfig(**config_kwargs)

        client = self._get_client()
        vectors: list[list[float]] = []
        for position, text in enumerate(texts):
            # gemini-embedding-2 aggregates multiple inputs into one vector, so
            # each chunk is embedded on its own to keep cache keys 1:1.
            try:
                response = client.models.embed_content(
                    model=self.model, contents=text, config=config
                )
            except Exception as exc:  # SDK raises provider-specific errors
                retryable, retry_after = _classify_google_error(exc)
                raise EmbeddingError(
                    f"google embedding failed: {exc}",
                    retryable=retryable,
                    retry_after=retry_after,
                ) from exc
            embeddings = getattr(response, "embeddings", None)
            if not embeddings:
                # A well-formed 200 with no vectors is a protocol-level anomaly,
                # not a transient outage; retrying the same request will not fix
                # it, so fail over instead.
                raise EmbeddingError(
                    "google embedding returned no vectors", retryable=False
                )
            values = getattr(embeddings[0], "values", None)
            if not values:
                raise EmbeddingError(
                    "google embedding returned an empty vector", retryable=False
                )
            vector = list(values)
            vectors.append(vector)
            # Report progress so a mid-batch failure does not throw away the
            # vectors that were already paid for.
            if on_vector is not None:
                on_vector(position, vector)
        return vectors


class JinaEmbeddingBackend:
    """Jina embeddings over plain HTTP, so ``httpx.MockTransport`` can drive it."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dims: int,
        base_url: str = "https://api.jina.ai/v1",
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.dims = dims
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client or httpx.Client(transport=transport)
        self._owns_client = client is None

    @property
    def max_batch_size(self) -> int:
        # 32 chunks * ~450 tokens stays ~11k-14k tokens per request, under
        # Jina Free Tier's 100k TPM and well below the 1024-item cap.
        return 32

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def embed(
        self,
        texts: Sequence[str],
        *,
        task_type: str | None,
        on_vector: Callable[[int, Sequence[float]], None] | None = None,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": list(texts),
            "dimensions": self.dims,
        }
        if task_type:
            payload["task"] = _JINA_TASKS.get(task_type.upper(), task_type)
        try:
            response = self._client.post(
                f"{self.base_url}/embeddings",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                timeout=self.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"jina embedding transport error: {exc}", retryable=True) from exc
        if 300 <= response.status_code < 400:
            raise EmbeddingError(
                f"jina embedding HTTP {response.status_code}: redirect not followed",
                retryable=False,
            )
        if response.status_code >= 400:
            retryable = response.status_code == 429 or response.status_code >= 500
            retry_after: float | None = None
            if response.status_code == 429:
                retry_after = parse_retry_after(response.headers.get("retry-after"))
                body = response.text.lower()
                if retry_after is None and (
                    "token rate limit" in body or "tokens per minute" in body
                ):
                    # A TPM 429 needs a full window to clear; retrying in a few
                    # seconds would just burn the remaining attempts.
                    retry_after = 62.0
            raise EmbeddingError(
                f"jina embedding HTTP {response.status_code}: {response.text[:200]}",
                retryable=retryable,
                retry_after=retry_after,
            )
        # Every error below is a malformed 2xx payload: the request was served,
        # so the shape will not change on a retry. Fail over instead.
        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingError(
                f"jina embedding returned invalid JSON: {exc}", retryable=False
            ) from exc
        if not isinstance(body, dict):
            raise EmbeddingError(
                "jina embedding returned a non-object payload", retryable=False
            )
        items = body.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingError(
                "jina embedding returned an unexpected payload", retryable=False
            )
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise EmbeddingError(
                    f"jina embedding data item {position} was not an object",
                    retryable=False,
                )
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingError(
                    f"jina embedding data item {position} had invalid index "
                    f"{index!r}; expected an integer",
                    retryable=False,
                )
        ordered = sorted(items, key=lambda item: item["index"])
        indices = [item["index"] for item in ordered]
        if indices != list(range(len(texts))):
            raise EmbeddingError(
                f"jina embedding returned indices {indices}; "
                f"expected exactly 0..{len(texts) - 1}",
                retryable=False,
            )
        try:
            vectors = [list(item["embedding"]) for item in ordered]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(
                f"jina embedding returned an unexpected payload: {exc}",
                retryable=False,
            ) from exc
        if on_vector is not None:
            for position, vector in enumerate(vectors):
                on_vector(position, vector)
        return vectors


class EmbeddingClient:
    """Cache-first embedding facade shared by both providers."""

    def __init__(
        self,
        config: EmbeddingsConfig,
        cache: SqliteCache,
        *,
        api_key_resolver: Callable[[str], str | None] | None = None,
        backend_factory: (
            Callable[[str, EmbeddingProviderConfig, str], EmbeddingBackend] | None
        ) = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
        backoff_cap_s: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._cache = cache
        self._resolve_key = api_key_resolver or make_api_key_resolver()
        self._backend_factory = backend_factory or (
            lambda name, cfg, key: _default_backend(name, cfg, key, transport)
        )
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random(0)
        # Per-provider pacing buckets, created lazily from the provider config.
        self._rpm_buckets: dict[str, TokenBucket] = {}
        self._tpm_buckets: dict[str, TokenBucketTPM] = {}

    def _pace(
        self, provider: str, cfg: EmbeddingProviderConfig, texts: Sequence[str]
    ) -> None:
        """Wait if sending ``texts`` would exceed the provider's RPM/TPM budget."""
        if cfg.rpm is not None:
            rpm_bucket = self._rpm_buckets.get(provider)
            if rpm_bucket is None:
                rpm_bucket = TokenBucket(
                    cfg.rpm, clock=self._clock, sleep=self._sleep
                )
                self._rpm_buckets[provider] = rpm_bucket
            rpm_bucket.acquire(1.0)
        if cfg.tpm is not None:
            tpm_bucket = self._tpm_buckets.get(provider)
            if tpm_bucket is None:
                tpm_bucket = TokenBucketTPM(
                    cfg.tpm, clock=self._clock, sleep=self._sleep
                )
                self._tpm_buckets[provider] = tpm_bucket
            # ~3 characters per token: safe for prose, may undercount dense tables.
            estimated = sum(max(1, len(text) // 3) for text in texts)
            tpm_bucket.acquire(float(estimated))

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: str | None = None,
    ) -> EmbeddingResult:
        if not texts:
            dims = (
                self._config.providers[self._config.ordered_providers[0]].dims
                if self._config.ordered_providers
                else 0
            )
            return EmbeddingResult(
                vectors=np.zeros((0, dims), dtype=np.float32),
                provider_used="none",
                model_used="none",
                cache_hits=0,
                cache_misses=0,
            )

        failures: list[str] = []
        for name in self._config.ordered_providers:
            cfg = self._config.providers[name]
            if not cfg.is_configured:
                failures.append(f"{name}: unconfigured_env:{','.join(cfg.unresolved_env)}")
                continue
            api_key = self._resolve_key(cfg.api_key_env)
            if not api_key:
                failures.append(f"{name}: missing_api_key:{cfg.api_key_env}")
                continue

            effective_task = task_type if task_type is not None else cfg.task_type
            model_id = f"{cfg.model}@{cfg.dims}:{effective_task or 'default'}"
            hashes = [sha256_text(text) for text in texts]
            cached = [
                self._cache.get_embedding(digest, model_id, cfg.dims) for digest in hashes
            ]
            hits = sum(1 for vector in cached if vector is not None)
            if hits == len(texts):
                return EmbeddingResult(
                    vectors=np.vstack([vector for vector in cached if vector is not None]),
                    provider_used=name,
                    model_used=cfg.model,
                    cache_hits=hits,
                    cache_misses=0,
                )

            missing = [index for index, vector in enumerate(cached) if vector is None]
            cache_misses = len(missing)
            indices_by_hash: dict[str, list[int]] = {}
            for index in missing:
                indices_by_hash.setdefault(hashes[index], []).append(index)

            backend: EmbeddingBackend | None = None
            try:
                # Build the backend once and reuse it across retries so a
                # transient failure does not pay for a new TLS handshake.
                backend = self._backend_factory(name, cfg, api_key)
                for attempt in range(self._max_retries + 1):
                    # Recompute from the cache each attempt: vectors stored by an
                    # earlier sub-batch are excluded, so a retry never re-sends them.
                    pending = [index for index in missing if cached[index] is None]
                    if not pending:
                        break
                    batch: list[int] = []
                    seen: set[str] = set()
                    for index in pending:
                        digest = hashes[index]
                        if digest not in seen:
                            seen.add(digest)
                            batch.append(index)
                    try:
                        self._embed_batch(
                            name,
                            backend,
                            cfg,
                            model_id,
                            texts,
                            hashes,
                            batch,
                            indices_by_hash,
                            effective_task,
                            cached,
                        )
                    except EmbeddingError as exc:
                        # An explicit provider cooldown beyond the ceiling (e.g.
                        # Retry-After: 3600) is not slept through: fail this
                        # provider now so the next one is tried immediately.
                        cooldown_too_long = (
                            exc.retry_after is not None
                            and exc.retry_after > _MAX_RETRY_AFTER_S
                        )
                        if (
                            exc.retryable
                            and not cooldown_too_long
                            and attempt < self._max_retries
                        ):
                            # Honour a provider cooldown (e.g. a TPM 429) instead
                            # of the short exponential backoff, which would burn
                            # every retry inside the still-blocked window.
                            if exc.retry_after is not None:
                                delay = exc.retry_after
                            else:
                                delay = compute_backoff(
                                    attempt,
                                    base_s=self._backoff_base_s,
                                    cap_s=self._backoff_cap_s,
                                    rng=self._rng,
                                )
                            self._sleep(delay)
                            continue
                        failures.append(f"{name}: {exc}")
                        break
            except EmbeddingError as exc:
                failures.append(f"{name}: {exc}")
                continue
            finally:
                if backend is not None:
                    close = getattr(backend, "close", None)
                    if callable(close):
                        close()

            if any(cached[index] is None for index in missing):
                continue

            return EmbeddingResult(
                vectors=np.vstack([vector for vector in cached if vector is not None]),
                provider_used=name,
                model_used=cfg.model,
                cache_hits=hits,
                cache_misses=cache_misses,
            )

        raise AllEmbeddingProvidersFailed(
            "no embedding provider available: " + "; ".join(failures)
        )

    def _embed_batch(
        self,
        provider_name: str,
        backend: EmbeddingBackend,
        cfg: EmbeddingProviderConfig,
        model_id: str,
        texts: Sequence[str],
        hashes: Sequence[str],
        batch: Sequence[int],
        indices_by_hash: dict[str, list[int]],
        task_type: str | None,
        cached: list[np.ndarray | None],
    ) -> None:
        """Embed one deduplicated batch, caching each vector as it arrives.

        The batch is a list of indices into ``texts`` (it may be sparse when
        only some cache entries were missing). It is split into sub-batches no
        larger than ``backend.max_batch_size`` so providers with per-request
        item caps (e.g. Jina) never reject the whole batch. Each sub-batch is
        paced against the provider's RPM/TPM budget before it is sent.
        """

        max_batch = backend.max_batch_size
        if max_batch <= 0:
            # A misconfigured backend cannot be fixed by retrying.
            raise EmbeddingError(
                f"backend {type(backend).__name__} has invalid max_batch_size={max_batch}",
                retryable=False,
            )

        def store(absolute_index: int, vector: Sequence[float]) -> None:
            digest = hashes[absolute_index]
            normalised = _normalise(vector, cfg.dims)
            self._cache.put_embedding(digest, model_id, cfg.dims, normalised)
            for duplicate in indices_by_hash[digest]:
                cached[duplicate] = normalised

        embedded = 0
        for offset in range(0, len(batch), max_batch):
            sub_batch = batch[offset : offset + max_batch]
            sub_texts = [texts[index] for index in sub_batch]
            self._pace(provider_name, cfg, sub_texts)

            def on_vector(
                position: int, vector: Sequence[float], *, _sub=sub_batch
            ) -> None:
                store(_sub[position], vector)

            fresh = backend.embed(
                sub_texts,
                task_type=task_type,
                on_vector=on_vector,
            )
            if len(fresh) != len(sub_batch):
                # A backend contract violation is deterministic, not transient.
                raise EmbeddingError(
                    f"backend returned {len(fresh)} vectors for {len(sub_batch)} inputs",
                    retryable=False,
                )
            for position, vector in enumerate(fresh):
                absolute_index = sub_batch[position]
                if cached[absolute_index] is None:
                    store(absolute_index, vector)
            embedded += len(fresh)

        if embedded != len(batch):
            raise EmbeddingError(
                f"accumulated {embedded} vectors for {len(batch)} inputs",
                retryable=False,
            )


def _default_backend(
    name: str,
    cfg: EmbeddingProviderConfig,
    api_key: str,
    transport: httpx.BaseTransport | None,
) -> EmbeddingBackend:
    model = cfg.model.lower()
    if model.startswith("gemini-embedding"):
        return GoogleEmbeddingBackend(
            api_key=api_key,
            model=cfg.model,
            dims=cfg.dims,
            timeout_s=cfg.timeout_s,
            base_url=cfg.base_url,
            api_version=cfg.api_version or "v1beta",
        )
    if model.startswith("jina-"):
        return JinaEmbeddingBackend(
            api_key=api_key,
            model=cfg.model,
            dims=cfg.dims,
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            transport=transport,
        )
    raise EmbeddingError(
        f"provider {name!r} uses unsupported embedding model {cfg.model!r}; "
        "expected a 'gemini-embedding*' or 'jina-*' model",
        retryable=False,
    )


def _normalise(vector: Sequence[float], dims: int) -> np.ndarray:
    try:
        array = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError(
            f"embedding vector is not numeric: {exc}", retryable=False
        ) from exc
    if array.ndim != 1:
        raise EmbeddingError(
            f"embedding must be 1-D, got shape {array.shape}", retryable=False
        )
    if array.size != dims:
        raise EmbeddingError(
            f"embedding has {array.size} dims, expected {dims}", retryable=False
        )
    if not np.all(np.isfinite(array)):
        raise EmbeddingError(
            "embedding vector contains non-finite values", retryable=False
        )
    values = array.astype(np.float64)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm == 0.0:
        raise EmbeddingError(
            "embedding vector has zero norm or non-finite values", retryable=False
        )
    return (values / norm).astype(np.float32)


