"""ASCII-clean text normalization and quality filtering for the Game Boy LLM corpus.

The interactive Game Boy shell renders printable ASCII (``0x20..0x7E``) plus
newline (``\\n``).  Furthermore, neither ``gbtrain.tokenizer.BPEModel`` nor
``gbf-data::bpe::BpeModel`` reserves special-token IDs: every token is pure
UTF-8/ASCII bytes split by ``_PATTERN``.  Using ``\\n\\n`` as the document
separator keeps the stream 100% printable ASCII, merges cleanly into a single
BPE token under ``\\s+``, renders as a clean blank line on the DMG transcript,
and works natively with truncated-BPTT streams in ``gbtrain.data``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum

DEFAULT_DOC_SEPARATOR = "\n\n"

# Explicit Unicode -> ASCII folding applied BEFORE NFKD decomposition so
# typographic punctuation, non-decomposing Latin letters, and common symbols
# transliterate cleanly without leaving stray non-ASCII code points.
_TYPOGRAPHY_MAP: dict[int, str] = str.maketrans(
    {
        # Single quotes / primes / apostrophes
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u02bc": "'",
        "\u02b9": "'",
        "\u2039": "'",
        "\u203a": "'",
        # Double quotes / guillemets
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        # Hyphens / en-dash / em-dash / minus
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
        # Ellipsis
        "\u2026": "...",
        # Unicode spaces -> ASCII space
        "\u00a0": " ",
        "\u1680": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
        # Zero-width / invisible / soft hyphen -> drop cleanly
        "\u00ad": "",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\u2060": "",
        "\ufeff": "",
        # Bullets and middle dots
        "\u2022": "-",
        "\u2023": "-",
        "\u25e6": "-",
        "\u2043": "-",
        "\u2219": "-",
        "\u25aa": "-",
        "\u25ab": "-",
        "\u25cf": "-",
        "\u00b7": ".",
        # Non-NFKD-decomposing Latin characters
        "\u00c6": "AE",
        "\u00e6": "ae",
        "\u0152": "OE",
        "\u0153": "oe",
        "\u00df": "ss",
        "\u1e9e": "SS",
        "\u00d8": "O",
        "\u00f8": "o",
        "\u0141": "L",
        "\u0142": "l",
        "\u0110": "D",
        "\u0111": "d",
        "\u00d0": "D",
        "\u00f0": "d",
        "\u00de": "Th",
        "\u00fe": "th",
        "\u0131": "i",
        # Common fractions, math, arrows, legal symbols
        "\u00bd": "1/2",
        "\u00bc": "1/4",
        "\u00be": "3/4",
        "\u2153": "1/3",
        "\u2154": "2/3",
        "\u00d7": "x",
        "\u00f7": "/",
        "\u00b1": "+/-",
        "\u2260": "!=",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2248": "~",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2194": "<->",
        "\u00a9": "(c)",
        "\u00ae": "(R)",
        "\u2122": "(TM)",
        "\u20ac": "EUR ",
        "\u00a3": "GBP ",
        "\u00a5": "JPY ",
        "\u00a2": " cents",
    }
)

_DEGREE_UNIT_RE = re.compile(r"\u00b0\s*([CFK])\b")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HRULE_LINE_RE = re.compile(r"^[-=*_~#]{3,}$")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]{1,120})\*\*")

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MARKUP_RE = re.compile(
    r"(?:</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>\n]{0,80})?>|\{\{|\}\}|\[\[|\]\]|\|\s*---)",
)
_CODE_LINE_RE = re.compile(
    r"(?:^\s*(?:def |class |import |from \S+ import |function |const |let |var |#include|public |private |protected |return |if\s*\(|for\s*\(|while\s*\()|"
    r"[;{}]\s*$|=>|===|!==|\bstd::|\bprintln!)",
)
_CHAR_RUN_RE = re.compile(r"(\S)\1{14,}")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")

_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "all rights reserved",
    "privacy policy",
    "terms of service",
    "terms and conditions",
    "cookie policy",
    "cookies to improve",
    "subscribe to our newsletter",
    "sign up for our newsletter",
    "javascript is disabled",
    "enable javascript",
    "skip to main content",
    "click here to",
    "404 not found",
    "page not found",
    "this article is a stub",
    "you can help wikipedia by expanding it",
)

_WIKI_DISAMBIG_RE = re.compile(
    r"\b(?:may refer to|can refer to|is the name of several)\s*:",
    re.IGNORECASE,
)

_PROSE_STUB_OR_LIST_RE = re.compile(
    r"(?:^(?:List of |Timeline of |Index of |Outline of |Category:|Template:)|"
    r"\bis a (?:commune|municipality|village|hamlet|parish|census-designated place|township|unincorporated community) in\b)",
    re.IGNORECASE,
)
_BULLET_OR_YEAR_LIST_LINE_RE = re.compile(
    r"^(?:[-*+]\s+|\d{1,4}\s*[-.)]\s+|[A-Z][A-Za-z0-9 .,'-]{0,30}:\s*$)"
)

_WIKI_TRAILING_SECTION_RE = re.compile(
    r"\n\s*(?:={2,}\s*)?"
    r"(?:References|Related pages|Other websites|See also|External links|"
    r"Further reading|Sources|Notes|Bibliography|Footnotes|Categories)"
    r"(?:\s*={2,})?\s*\n",
    re.IGNORECASE,
)


class DropReason(str, Enum):
    """Reason why a candidate document was rejected by the quality filter."""

    EMPTY = "empty"
    RAW_NON_ASCII = "raw_non_ascii"
    UNMAPPABLE_ASCII = "unmappable_ascii"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    TOO_FEW_WORDS = "too_few_words"
    LOW_ALPHA_RATIO = "low_alpha_ratio"
    HIGH_DIGIT_RATIO = "high_digit_ratio"
    HIGH_SYMBOL_RATIO = "high_symbol_ratio"
    EXCESSIVE_URLS = "excessive_urls"
    EXCESSIVE_MARKUP = "excessive_markup"
    EXCESSIVE_TABLES = "excessive_tables"
    EXCESSIVE_CODE = "excessive_code"
    BOILERPLATE = "boilerplate"
    REPETITIVE = "repetitive"
    LIST_OR_STUB = "list_or_stub"


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for ASCII-clean general-knowledge corpus filtering."""

    min_chars: int = 200
    max_chars: int = 100_000
    min_words: int = 35
    max_raw_non_ascii_ratio: float = 0.08
    max_unmappable_ratio: float = 0.01
    min_alpha_ratio: float = 0.60
    max_digit_ratio: float = 0.20
    max_symbol_ratio: float = 0.15
    max_urls: int = 3
    max_urls_per_1k_chars: float = 2.0
    max_markup_hits: int = 2
    max_table_line_ratio: float = 0.15
    max_code_line_ratio: float = 0.15
    max_boilerplate_hits: int = 1
    max_dup_line_ratio: float = 0.30
    max_dup_ngram_ratio: float = 0.30
    ngram_size: int = 5
    strip_markdown: bool = True
    prose_only: bool = False
    max_bullet_line_ratio: float = 0.20
    min_median_line_chars: int = 45


@dataclass(frozen=True)
class NormalizationResult:
    """Result of ASCII normalization before quality filtering."""

    text: str
    raw_len: int
    raw_non_ascii_count: int
    unmappable_count: int

    @property
    def raw_non_ascii_ratio(self) -> float:
        return self.raw_non_ascii_count / max(1, self.raw_len)

    @property
    def unmappable_ratio(self) -> float:
        return self.unmappable_count / max(1, self.raw_len)


@dataclass(frozen=True)
class CleanResult:
    """Result of normalizing and filtering one candidate document."""

    text: str | None
    drop_reason: DropReason | None = None
    raw_non_ascii_ratio: float = 0.0
    unmappable_ratio: float = 0.0

    @property
    def accepted(self) -> bool:
        return self.text is not None and self.drop_reason is None


@dataclass
class FilterStats:
    """Aggregate accept/reject counters across a corpus build."""

    seen: int = 0
    accepted: int = 0
    rejected: int = 0
    duplicate: int = 0
    dropped_by_reason: dict[str, int] = field(default_factory=dict)

    def record_drop(self, reason: DropReason) -> None:
        self.rejected += 1
        key = reason.value
        self.dropped_by_reason[key] = self.dropped_by_reason.get(key, 0) + 1

    def to_dict(self) -> dict:
        return {
            "seen": self.seen,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "duplicate": self.duplicate,
            "dropped_by_reason": dict(sorted(self.dropped_by_reason.items())),
        }


def is_printable_ascii_text(text: str) -> bool:
    """Return True iff every char is printable ASCII (0x20..0x7E) or ``\\n``."""
    for ch in text:
        code = ord(ch)
        if code != 0x0A and not (0x20 <= code <= 0x7E):
            return False
    return True


def strip_wiki_trailing_sections(text: str) -> str:
    """Remove trailing Wikipedia reference/link sections (References, See also, etc.)."""
    m = _WIKI_TRAILING_SECTION_RE.search(text)
    if m is not None and m.start() >= 100:
        return text[: m.start()].rstrip()
    return text


def format_wikipedia_article(title: str | None, text: str) -> str:
    """Format a Simple Wikipedia article as clean plain text with its title."""
    body = strip_wiki_trailing_sections(text or "").strip()
    clean_title = (title or "").strip()
    if not clean_title:
        return body
    if not body:
        return ""
    if body.lower().startswith(clean_title.lower()):
        return body
    return f"{clean_title}\n\n{body}"


def normalize_ascii(text: str, *, strip_markdown: bool = True) -> NormalizationResult:
    """Normalize Unicode typography/accents and whitespace into clean printable ASCII.

    Guarantees that ``result.text`` contains ONLY bytes in ``0x20..0x7E`` plus
    ``\\n``, with consistent single-space word spacing and ``\\n\\n`` paragraph
    breaks.
    """
    if not text:
        return NormalizationResult(
            text="",
            raw_len=0,
            raw_non_ascii_count=0,
            unmappable_count=0,
        )

    raw_len = len(text)
    raw_non_ascii_count = sum(1 for ch in text if ord(ch) > 0x7E)

    # 1. Line endings and tabs first
    s = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")

    # 2. Degree sign handling ("25°C" -> "25 deg C", "90°" -> "90 deg")
    if "\u00b0" in s:
        s = _DEGREE_UNIT_RE.sub(r" deg \1", s).replace("\u00b0", " deg")

    # 3. Explicit typographic / Latin ligature / symbol folding
    s = s.translate(_TYPOGRAPHY_MAP)

    # 4. NFKD decomposition + combining-mark stripping (accents -> base ASCII)
    if not s.isascii():
        s = "".join(
            ch for ch in unicodedata.normalize("NFKD", s) if unicodedata.combining(ch) == 0
        )

    # 5. Keep ONLY printable ASCII (0x20..0x7E) + '\n'; count dropped chars
    out_chars: list[str] = []
    unmappable_count = 0
    for ch in s:
        code = ord(ch)
        if code == 0x0A or 0x20 <= code <= 0x7E:
            out_chars.append(ch)
        else:
            unmappable_count += 1
    ascii_text = "".join(out_chars)

    # 6. Clean per-line spacing, optional light markdown cleanup, and paragraph breaks
    cleaned_lines: list[str] = []
    for line in ascii_text.split("\n"):
        line = _MULTI_SPACE_RE.sub(" ", line.strip())
        if strip_markdown:
            if _HRULE_LINE_RE.match(line):
                cleaned_lines.append("")
                continue
            line = _MD_HEADING_RE.sub("", line)
            if "**" in line:
                line = _MD_BOLD_RE.sub(r"\1", line)
        cleaned_lines.append(line)

    normalized = "\n".join(cleaned_lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized).strip()

    return NormalizationResult(
        text=normalized,
        raw_len=raw_len,
        raw_non_ascii_count=raw_non_ascii_count,
        unmappable_count=unmappable_count,
    )


def _has_excessive_repetition(text: str, cfg: FilterConfig) -> bool:
    """Detect degenerate character runs, repeated lines, or repeated word n-grams."""
    if _CHAR_RUN_RE.search(text):
        return True

    long_lines = [ln for ln in text.split("\n") if len(ln) >= 20]
    if len(long_lines) >= 4:
        dup_line_ratio = 1.0 - (len(set(long_lines)) / len(long_lines))
        if dup_line_ratio > cfg.max_dup_line_ratio:
            return True

    words = [w.lower() for w in _WORD_RE.findall(text)]
    n = cfg.ngram_size
    if len(words) >= max(40, n * 4):
        total_ngrams = len(words) - n + 1
        ngrams = {tuple(words[i : i + n]) for i in range(total_ngrams)}
        dup_ngram_ratio = 1.0 - (len(ngrams) / total_ngrams)
        if dup_ngram_ratio > cfg.max_dup_ngram_ratio:
            return True

    return False


def clean_document(
    raw_text: str,
    cfg: FilterConfig | None = None,
) -> CleanResult:
    """Normalize ``raw_text`` to clean printable ASCII and apply quality filters."""
    if cfg is None:
        cfg = FilterConfig()

    if not raw_text or not raw_text.strip():
        return CleanResult(text=None, drop_reason=DropReason.EMPTY)

    # Check raw markup/URLs BEFORE markdown/ASCII cleanup so HTML/wiki tags are caught
    url_hits = len(_URL_RE.findall(raw_text))
    markup_hits = len(_MARKUP_RE.findall(raw_text))

    norm = normalize_ascii(raw_text, strip_markdown=cfg.strip_markdown)
    text = norm.text

    if not text:
        return CleanResult(
            text=None,
            drop_reason=DropReason.EMPTY,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    if norm.raw_non_ascii_ratio > cfg.max_raw_non_ascii_ratio:
        return CleanResult(
            text=None,
            drop_reason=DropReason.RAW_NON_ASCII,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    if norm.unmappable_ratio > cfg.max_unmappable_ratio:
        return CleanResult(
            text=None,
            drop_reason=DropReason.UNMAPPABLE_ASCII,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    n_chars = len(text)
    if n_chars < cfg.min_chars:
        return CleanResult(
            text=None,
            drop_reason=DropReason.TOO_SHORT,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )
    if cfg.max_chars > 0 and n_chars > cfg.max_chars:
        return CleanResult(
            text=None,
            drop_reason=DropReason.TOO_LONG,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    # URL & markup checks
    urls_per_1k = url_hits * 1000.0 / max(1, n_chars)
    if url_hits > cfg.max_urls or (url_hits >= 2 and urls_per_1k > cfg.max_urls_per_1k_chars):
        return CleanResult(
            text=None,
            drop_reason=DropReason.EXCESSIVE_URLS,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )
    if markup_hits > cfg.max_markup_hits:
        return CleanResult(
            text=None,
            drop_reason=DropReason.EXCESSIVE_MARKUP,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    # Word and character-class composition checks
    words = _WORD_RE.findall(text)
    if len(words) < cfg.min_words:
        return CleanResult(
            text=None,
            drop_reason=DropReason.TOO_FEW_WORDS,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    non_ws = 0
    alpha = 0
    digits = 0
    symbols = 0
    for ch in text:
        if ch == " " or ch == "\n":
            continue
        non_ws += 1
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            alpha += 1
        elif "0" <= ch <= "9":
            digits += 1
        else:
            symbols += 1

    denom = max(1, non_ws)
    if (alpha / denom) < cfg.min_alpha_ratio:
        return CleanResult(
            text=None,
            drop_reason=DropReason.LOW_ALPHA_RATIO,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )
    if (digits / denom) > cfg.max_digit_ratio:
        return CleanResult(
            text=None,
            drop_reason=DropReason.HIGH_DIGIT_RATIO,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )
    if (symbols / denom) > cfg.max_symbol_ratio:
        return CleanResult(
            text=None,
            drop_reason=DropReason.HIGH_SYMBOL_RATIO,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    # Table and code line density checks
    non_empty_lines = [ln for ln in text.split("\n") if ln]
    if non_empty_lines:
        table_lines = sum(1 for ln in non_empty_lines if ln.count("|") >= 2)
        if table_lines >= 2 and (table_lines / len(non_empty_lines)) > cfg.max_table_line_ratio:
            return CleanResult(
                text=None,
                drop_reason=DropReason.EXCESSIVE_TABLES,
                raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
                unmappable_ratio=norm.unmappable_ratio,
            )

        code_lines = sum(1 for ln in non_empty_lines if _CODE_LINE_RE.search(ln))
        if code_lines >= 2 and (code_lines / len(non_empty_lines)) > cfg.max_code_line_ratio:
            return CleanResult(
                text=None,
                drop_reason=DropReason.EXCESSIVE_CODE,
                raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
                unmappable_ratio=norm.unmappable_ratio,
            )

        if cfg.prose_only:
            if _PROSE_STUB_OR_LIST_RE.search(text[:300]):
                return CleanResult(
                    text=None,
                    drop_reason=DropReason.LIST_OR_STUB,
                    raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
                    unmappable_ratio=norm.unmappable_ratio,
                )
            bullet_lines = sum(
                1 for ln in non_empty_lines if _BULLET_OR_YEAR_LIST_LINE_RE.match(ln)
            )
            if bullet_lines >= 2 and (bullet_lines / len(non_empty_lines)) > cfg.max_bullet_line_ratio:
                return CleanResult(
                    text=None,
                    drop_reason=DropReason.LIST_OR_STUB,
                    raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
                    unmappable_ratio=norm.unmappable_ratio,
                )
            if len(non_empty_lines) >= 5:
                lengths = sorted(len(ln) for ln in non_empty_lines)
                median_len = lengths[len(lengths) // 2]
                if median_len < cfg.min_median_line_chars:
                    return CleanResult(
                        text=None,
                        drop_reason=DropReason.LIST_OR_STUB,
                        raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
                        unmappable_ratio=norm.unmappable_ratio,
                    )

    # Boilerplate and Wikipedia disambiguation checks
    lowered = text.lower()
    if _WIKI_DISAMBIG_RE.search(text[:300]):
        return CleanResult(
            text=None,
            drop_reason=DropReason.BOILERPLATE,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )
    boilerplate_hits = sum(1 for phrase in _BOILERPLATE_PHRASES if phrase in lowered)
    if boilerplate_hits > cfg.max_boilerplate_hits:
        return CleanResult(
            text=None,
            drop_reason=DropReason.BOILERPLATE,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    # Repetition checks
    if _has_excessive_repetition(text, cfg):
        return CleanResult(
            text=None,
            drop_reason=DropReason.REPETITIVE,
            raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
            unmappable_ratio=norm.unmappable_ratio,
        )

    return CleanResult(
        text=text,
        drop_reason=None,
        raw_non_ascii_ratio=norm.raw_non_ascii_ratio,
        unmappable_ratio=norm.unmappable_ratio,
    )
