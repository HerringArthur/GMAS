"""Render search results without JSON transport escapes or repeated evidence."""

import json
import re


_INFORMATION = re.compile(r"(\s*<information>)(.*)(</information>\s*)", re.DOTALL)
_DOC = re.compile(r"^Doc[ \t]+\d+:[ \t]*", re.MULTILINE)
_OMITTED = "[Repeated Doc omitted]"


def _decode_result(value):
    # Decode only valid JSON envelopes/strings. Applying unicode_escape to raw
    # text corrupts Unicode and literal backslashes in retrieved documents.
    for _ in range(8):
        if isinstance(value, dict):
            if not isinstance(value.get("result"), str):
                break
            value = value["result"]
        elif isinstance(value, str):
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                break
            if not isinstance(decoded, str) and not (
                isinstance(decoded, dict) and isinstance(decoded.get("result"), str)
            ):
                break
            value = decoded
        else:
            break
    return value if isinstance(value, str) else str(value)


class SearchResultRenderer:
    """Keep first occurrences within one environment's visible history window.

    Matching ignores whitespace, but preserves case, punctuation and numbers.
    Create a fresh renderer for each fetch so an evicted document cannot cause
    its only remaining copy to be hidden. Stored observations remain intact.
    """

    def __init__(self):
        self._docs = set()
        self._paragraphs = set()

    def render(self, observation):
        wrapped = _INFORMATION.fullmatch(observation) if isinstance(observation, str) else None
        text = _decode_result(wrapped[2] if wrapped else observation)
        # Each query's results are separated by a standalone '---' line.
        parts = re.split(r"(?m)^([ \t]*---[ \t]*)$", text)
        for index in range(0, len(parts), 2):
            parts[index] = self._render_docs(parts[index])
        text = "".join(parts)
        return wrapped[1] + text + wrapped[3] if wrapped else text

    def _render_docs(self, text):
        headers = list(_DOC.finditer(text))
        if not headers:
            return self._render_paragraphs(text)
        parts = [self._render_paragraphs(text[:headers[0].start()])]
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
            body = text[header.end():end]
            key = " ".join(body.split())
            if key and key in self._docs:
                rendered = _OMITTED + ("\n" if body.endswith("\n") else "")
            else:
                if key:
                    self._docs.add(key)
                rendered = self._render_paragraphs(body)
            parts.append(header[0] + rendered)
        return "".join(parts)

    def _render_paragraphs(self, text):
        parts = re.split(r"(\n[ \t]*\n)", text)
        for index in range(0, len(parts), 2):
            paragraph = parts[index]
            key = " ".join(paragraph.split())
            if not key:
                continue
            if key in self._paragraphs:
                # Retain boundary whitespace so the next Doc stays on its own line.
                start = len(paragraph) - len(paragraph.lstrip())
                end = len(paragraph.rstrip())
                parts[index] = paragraph[:start] + _OMITTED + paragraph[end:]
            else:
                self._paragraphs.add(key)
        return "".join(parts)
