"""Compact, deterministic search state for routing without document bodies."""

import re

from .search_results import _DOC, _INFORMATION, _OMITTED, _decode_result


def search_history_state(records):
    """Count unique Doc bodies across an episode, ignoring rank and whitespace.

    Unknown/malformed results have an unknown count, never a fabricated zero.
    The unit is a retrieved passage (Doc), not an underlying web page.
    """
    seen = set()
    history = []
    for step, record in enumerate(records, 1):
        query = re.fullmatch(r"\s*<search>(.*?)</search>\s*", record["search"], re.DOTALL)
        if query is None:
            continue
        observation = record["information"]
        wrapped = _INFORMATION.fullmatch(observation) if isinstance(observation, str) else None
        text = _decode_result(wrapped[2] if wrapped else observation)
        returned, new = 0, 0
        for block in re.split(r"(?m)^[ \t]*---[ \t]*$", text):
            headers = list(_DOC.finditer(block))
            for index, header in enumerate(headers):
                end = headers[index + 1].start() if index + 1 < len(headers) else len(block)
                body = " ".join(block[header.end():end].split())
                if not body:
                    continue
                returned += 1
                if body == _OMITTED:
                    continue
                if body not in seen:
                    new += 1
                    seen.add(body)
        if returned:
            status = "ok"
        elif text.strip() == "No search results found.":
            status = "no_results"
        else:
            status = "unavailable"
            new = None
        history.append({"step": step, "query": query[1].strip(), "new_docs": new, "status": status})
    return history


def state_from_observation(text):
    """Compatibility for callers without structured state; counts are window-local."""
    introduction, _, history = text.partition("History:")
    question = re.search(
        r"(?:The question is:|Your question:)\s*(.*?)(?=\nYour team can access|\n\s*Prior to this step|\n\s*Now it's your turn|\Z)",
        introduction, re.DOTALL,
    )
    question = question[1].strip() if question else introduction.split("\nPrior to this step", 1)[0].strip()
    records = []
    # Mask evidence before finding step headers, so quoted 'Step N:' cannot split a record.
    masked = re.sub(r"<information>.*?</information>", lambda m: " " * len(m[0]), history, flags=re.DOTALL)
    headers = list(re.finditer(r"^Step (\d+):", masked, re.MULTILINE))
    steps = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(history)
        match = re.match(r"\s*(<search>.*?</search>)\s*(.*)", history[header.end():end], re.DOTALL)
        if match:
            records.append({"search": match[1], "information": match[2].strip()})
            steps.append(int(header[1]))
    searches = search_history_state(records)
    for entry, step in zip(searches, steps):
        entry["step"] = step
    return {"question": question, "searches": searches, "count_scope": "visible history only"}


def verification_state(report, candidate, step):
    """Summarize an already validated review; the excerpt is not a new judgment."""
    verdict = re.search(r"<verify>\s*(yes|no)\s*</verify>\s*$", report)
    if verdict is None:
        return None
    assessment = re.sub(r"<(think|next)>.*?</\1>", "", report[:verdict.start()], flags=re.DOTALL | re.IGNORECASE)
    assessment = " ".join(assessment.split())
    excerpt = assessment if len(assessment) <= 240 else assessment[:240].rstrip() + "…"
    return {"verdict": verdict[1], "excerpt": excerpt, "candidate": candidate, "env_step": step}


def render_search_state(state):
    lines = ["# Original Question", state["question"], "", "# Search History",
             f"New Doc counts: {state.get('count_scope', 'entire episode')}; exact body match ignoring whitespace."]
    if not state["searches"]:
        lines.append("Searches: None")
    for entry in state["searches"]:
        count = entry["new_docs"] if entry["new_docs"] is not None else "unknown"
        lines.append(f'Step {entry["step"]}: <search>{entry["query"]}</search>; new Docs: {count}; status: {entry["status"]}')
    return "\n".join(lines)


def render_verification(review, candidate, step):
    if not review:
        return "VERIFY: None"
    candidate_matches = (review["candidate"] or "").strip() == (candidate or "").strip()
    return (
        f'Latest VERIFY: {review["verdict"]} (environment step {review["env_step"]}).\n'
        f'Candidate unchanged since review: {"yes" if candidate_matches else "no"}. '
        f'Environment step unchanged since review: {"yes" if review["env_step"] == step else "no"}.\n'
        f'Review excerpt: {review["excerpt"]}'
    )
