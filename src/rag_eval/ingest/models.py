"""Canonical parsed-document models with strict offset invariants.

These models are the citation-invariance contract: a golden QA item points at
``(doc_id, page_num, evidence_quote)`` and resolves it through
``full_text[page.start_char:page.end_char]`` on the canonical document. The
validator therefore refuses any document whose page slices do not reproduce the
recorded page text exactly, or whose pages do not tile ``full_text`` gap-free
and overlap-free with the parser's ``'\n\n'`` page separator.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DOC_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class CanonicalPage(BaseModel):
    """One page of a canonical document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_num: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str
    table_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _span_is_ordered(self) -> CanonicalPage:
        if self.end_char < self.start_char:
            raise ValueError("end_char must be >= start_char")
        return self


class CanonicalDocument(BaseModel):
    """A fully parsed PDF with exact page-to-character offsets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1)
    source_url: str | None = None
    effective_date: str | None = None
    sha256: str
    page_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    token_count: int = Field(ge=0)
    full_text: str
    pages: list[CanonicalPage]

    @field_validator("doc_id")
    @classmethod
    def _valid_doc_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not DOC_ID_PATTERN.match(cleaned):
            raise ValueError("doc_id must be a lowercase slug such as 'fda-ai-ml-action-plan'")
        return cleaned

    @field_validator("sha256")
    @classmethod
    def _valid_sha256(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not SHA256_PATTERN.match(cleaned):
            raise ValueError("sha256 must be 64 hexadecimal characters")
        return cleaned

    @field_validator("full_text")
    @classmethod
    def _utf8_encodable(cls, value: str) -> str:
        # Lone surrogates (e.g. "\ud800") are legal Python str but raise on
        # .encode("utf-8"), which corpus_digest and the tokenizer rely on.
        # Reject them at the boundary so the failure is a validation error
        # rather than a UnicodeEncodeError deep inside the index build.
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                "full_text contains a character that is not UTF-8 encodable "
                "(lone surrogate?)"
            ) from exc
        return value

    @model_validator(mode="after")
    def _invariants(self) -> CanonicalDocument:
        if self.page_count != len(self.pages):
            raise ValueError(f"page_count {self.page_count} != len(pages) {len(self.pages)}")

        expected_numbers = list(range(1, len(self.pages) + 1))
        actual_numbers = [page.page_num for page in self.pages]
        if actual_numbers != expected_numbers:
            raise ValueError(f"pages must be numbered contiguously from 1, got {actual_numbers}")

        total_tables = sum(page.table_count for page in self.pages)
        if self.table_count != total_tables:
            raise ValueError(
                f"table_count {self.table_count} != sum(page.table_count) {total_tables}"
            )

        if self.full_text and not self.pages:
            raise ValueError(
                f"nonempty full_text of length {len(self.full_text)} requires at least "
                "one page, got 0"
            )

        for page in self.pages:
            if not 0 <= page.start_char <= page.end_char <= len(self.full_text):
                raise ValueError(
                    f"page {page.page_num} offsets [{page.start_char}:{page.end_char}] "
                    f"are outside full_text of length {len(self.full_text)}"
                )
            if self.full_text[page.start_char : page.end_char] != page.text:
                raise ValueError(
                    f"page {page.page_num} text does not match "
                    f"full_text[{page.start_char}:{page.end_char}]"
                )

        # Pages must tile full_text exactly as the canonical parser joins them:
        # page texts concatenated with the '\n\n' separator reproduce full_text,
        # so every citation slice is gap-free and overlap-free.
        if self.pages:
            if self.pages[0].start_char != 0:
                raise ValueError(
                    f"first page must start at char 0, got {self.pages[0].start_char}"
                )
            for previous, page in zip(self.pages, self.pages[1:], strict=False):
                # The gap must be exactly the '\n\n' separator, not merely two
                # characters: any other content between pages would be invisible
                # to consumers that rebuild text by joining the page slices.
                gap = self.full_text[previous.end_char : page.start_char]
                if gap != "\n\n":
                    raise ValueError(
                        f"pages must be joined by exactly the '\\n\\n' separator: "
                        f"page {previous.page_num} ends at char {previous.end_char} "
                        f"but page {page.page_num} starts at char {page.start_char} "
                        f"(found {gap!r})"
                    )
            if self.pages[-1].end_char != len(self.full_text):
                raise ValueError(
                    f"pages must cover full_text to its end: last page ends at char "
                    f"{self.pages[-1].end_char} but full_text has length {len(self.full_text)}"
                )
        return self


__all__ = ["CanonicalDocument", "CanonicalPage"]
