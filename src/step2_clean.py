"""Step 2: Clean — Whitespace, Header & Footer, Page Number, Duplicate Text, and Text Normalization."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import List, Tuple

from src.step1_ocr import PageOCR


@dataclass
class CleanedPage:
    page_number: int
    cleaned_text: str
    raw_char_count: int
    cleaned_char_count: int


@dataclass
class CleaningReport:
    pages: List[CleanedPage]
    normalized_chars_changed: int
    headers_footers_removed: int
    page_numbers_removed: int
    duplicates_removed: int
    whitespace_fixes: int
    removed_examples: List[str]


_PAGE_NUM_PATTERNS = [
    re.compile(r"^\s*page\s+\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-—–]\s*\d+\s*[-—–]\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    re.compile(r"^\s*\d{1,3}\s*$"),
]


def _normalize_text(text: str) -> Tuple[str, int]:
    """Apply Unicode NFKC normalization and standardize quotes, dashes, and line-break hyphens."""
    norm = unicodedata.normalize("NFKC", text)
    nfkc_changes = (
        sum(1 for a, b in zip(text, norm) if a != b)
        if len(text) == len(norm)
        else abs(len(text) - len(norm))
    )
    replacements = {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2014": "-",
        "\u2013": "-",
        "\u00a0": " ",
        "\u00ad": "",
        "\u200b": "",
    }
    rep_changes = 0
    for src, dst in replacements.items():
        cnt = norm.count(src)
        if cnt:
            rep_changes += cnt
            norm = norm.replace(src, dst)
    norm, hyp_cnt = re.subn(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", norm)
    norm, ctrl_cnt = re.subn(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", norm)
    return norm, nfkc_changes + rep_changes + hyp_cnt + ctrl_cnt


def _canonical_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lower())


def _is_page_number_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in _PAGE_NUM_PATTERNS)


def _strip_page_number_fragments(line: str) -> Tuple[str, int]:
    """Handle cases where footer and page number share a single OCR line."""
    removed = 0
    patterns = [
        re.compile(r"\s*\bpage\s+\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.IGNORECASE),
        re.compile(r"\s*[-—–]\s*\d+\s*[-—–]\s*$"),
    ]
    out = line
    for pat in patterns:
        new_out, n = pat.subn("", out)
        if n:
            removed += n
            out = new_out
    return out, removed


def _merge_wrapped_lines(lines: List[str]) -> Tuple[str, int]:
    """Rejoin OCR line wraps within paragraphs while keeping headings and paragraph breaks."""
    blocks: List[str] = []
    curr_para: List[str] = []
    heading_re = re.compile(r"^\d+(?:\.\d+)?\.?\s+[A-Z]")

    fixes = 0

    def flush():
        nonlocal fixes
        if curr_para:
            if len(curr_para) > 1:
                fixes += len(curr_para) - 1
            blocks.append(" ".join(curr_para))
            curr_para.clear()

    prev_blank = False
    for line in lines:
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned != line:
            fixes += 1
        if not cleaned:
            if prev_blank:
                fixes += 1
            prev_blank = True
            if curr_para and (curr_para[-1][-1] in '.!?:”\'"' or heading_re.match(curr_para[-1])):
                flush()
            continue
        prev_blank = False
        if heading_re.match(cleaned) and len(cleaned) < 110:
            flush()
            blocks.append(cleaned)
            continue
        curr_para.append(cleaned)
    flush()
    text = "\n\n".join(blocks)
    return text, fixes


def clean_ocr_pages(ocr_pages: List[PageOCR]) -> CleaningReport:
    """Run all 5 required cleaning steps across OCR pages while keeping page_number metadata."""
    normalized_texts: List[str] = []
    norm_changes = 0
    for page in ocr_pages:
        norm, ch = _normalize_text(page.raw_text)
        normalized_texts.append(norm)
        norm_changes += ch

    num_pages = len(normalized_texts)
    edge_counter: Counter[str] = Counter()
    page_lines_list: List[List[str]] = []

    for text in normalized_texts:
        raw_lines = [ln for ln in text.splitlines()]
        page_lines_list.append(raw_lines)
        non_empty = [ln for ln in raw_lines if ln.strip()]
        top_bottom = non_empty[:3] + non_empty[-3:]
        seen_on_page = set()
        for ln in top_bottom:
            stripped_ln, _ = _strip_page_number_fragments(ln)
            canon = _canonical_line(stripped_ln)
            if len(canon) >= 12 and canon not in seen_on_page:
                edge_counter[canon] += 1
                seen_on_page.add(canon)

    min_recurrence = max(2, num_pages // 2)
    recurring_hf = {canon for canon, cnt in edge_counter.items() if cnt >= min_recurrence}

    headers_footers_removed = 0
    page_numbers_removed = 0
    duplicates_removed = 0
    whitespace_fixes = 0
    removed_examples: List[str] = []

    seen_blocks: set[str] = set()
    cleaned_pages: List[CleanedPage] = []

    for page, raw_lines in zip(ocr_pages, page_lines_list):
        filtered_lines: List[str] = []
        for ln in raw_lines:
            if _is_page_number_line(ln):
                page_numbers_removed += 1
                if len(removed_examples) < 6:
                    removed_examples.append(f"[PageNum p.{page.page_number}] {ln.strip()}")
                continue

            ln_no_pnum, pnum_inline = _strip_page_number_fragments(ln)
            if pnum_inline:
                page_numbers_removed += pnum_inline

            canon = _canonical_line(ln_no_pnum)
            if canon in recurring_hf:
                headers_footers_removed += 1
                if len(removed_examples) < 6:
                    removed_examples.append(f"[Header/Footer p.{page.page_number}] {ln_no_pnum.strip()[:70]}")
                continue

            filtered_lines.append(ln_no_pnum)

        merged_text, ws_fix = _merge_wrapped_lines(filtered_lines)
        whitespace_fixes += ws_fix

        deduped_blocks: List[str] = []
        for block in merged_text.split("\n\n"):
            b_clean = block.strip()
            if not b_clean:
                continue
            b_canon = _canonical_line(b_clean)
            if len(b_canon) > 35 and b_canon in seen_blocks:
                duplicates_removed += 1
                if len(removed_examples) < 8:
                    removed_examples.append(f"[Duplicate p.{page.page_number}] {b_clean[:75]}...")
                continue
            if len(b_canon) > 35:
                seen_blocks.add(b_canon)
            deduped_blocks.append(b_clean)

        final_text = "\n\n".join(deduped_blocks)
        cleaned_pages.append(
            CleanedPage(
                page_number=page.page_number,
                cleaned_text=final_text,
                raw_char_count=page.ocr_char_count,
                cleaned_char_count=len(final_text),
            )
        )

    return CleaningReport(
        pages=cleaned_pages,
        normalized_chars_changed=norm_changes,
        headers_footers_removed=headers_footers_removed,
        page_numbers_removed=page_numbers_removed,
        duplicates_removed=duplicates_removed,
        whitespace_fixes=whitespace_fixes,
        removed_examples=removed_examples,
    )
