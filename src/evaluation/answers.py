from decimal import Decimal, InvalidOperation
import re
import unicodedata

from .benchmark import evidence


NUMBER = re.compile(r"(?<![\w.,])[-+−]?(?:\d{1,3}(?:[ ,.']\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)")
MAGNITUDE = re.compile(r"^\s*(?:de\s+)?(milliards?|billions?|mds?\b|bn\b|b\b|millions?|mn\b|m\b)", re.I)
CURRENCY = re.compile(r"^\s*(?:de\s+)?(?:USD\b|US\$|\$|(?:U\.?S\.?\s+)?dollars?\b"
                      r"(?!\s+(?:canadiens?|canadian|australiens?|australian)))", re.I)
BEFORE_CURRENCY = re.compile(r"(?:\bUSD|US\$|\$)\s*$", re.I)
PERCENT = re.compile(r"^\s*(?:%|percent\b|per cent\b|pour\s+cent\b)", re.I)
STRIP_CITATIONS = re.compile(r"\[S\d+(?:\s*,\s*S\d+)*\]")


def decimal_value(raw: str, language: str) -> Decimal:
    raw = raw.replace(" ", "").replace("'", "").replace("−", "-")
    if "." in raw and "," in raw:
        decimal = max(raw.rfind("."), raw.rfind(","))
        return Decimal(re.sub(r"[.,]", "", raw[:decimal]) + "." + raw[decimal + 1:])
    separator = "." if "." in raw else ","
    parts = raw.split(separator)
    if len(parts) > 1 and all(len(part) == 3 for part in parts[1:]) and (
        len(parts) > 2 or separator != ("," if language == "fr" else ".")
    ):
        return Decimal("".join(parts))
    return Decimal(raw.replace(",", "."))


def amount_candidates(answer: str, language: str) -> list[dict]:
    text = STRIP_CITATIONS.sub("", unicodedata.normalize("NFKC", answer).replace("’", "'").replace("**", ""))
    mentions = []
    for match in NUMBER.finditer(text):
        tail = text[match.end():]
        magnitude = MAGNITUDE.match(tail)
        prefix_currency = bool(BEFORE_CURRENCY.search(text[:match.start()]))
        currency_suffix = CURRENCY.match(tail[magnitude.end():] if magnitude else tail)
        if magnitude is None and currency_suffix:
            magnitude = MAGNITUDE.match(tail[currency_suffix.end():])
        currency = prefix_currency or currency_suffix is not None
        density = magnitude[1].lower() if magnitude else ""
        local_lang = "en" if density.startswith("billion") else "fr" if density.startswith("milliard") else language
        try:
            value = decimal_value(match[0], local_lang)
        except InvalidOperation:
            continue
        if PERCENT.match(tail):
            mentions.append({"raw": match[0], "value": value, "unit": "%"})
        elif magnitude:
            factor = Decimal(1000 if density.startswith(("milliard", "md", "b")) else 1)
            mentions.append({"raw": match[0], "value": value * factor, "unit": "USD_million" if currency else "monetary_scale",
                             "factor": factor})
        elif currency:
            mentions.append({"raw": match[0], "value": value / 1_000_000, "unit": "USD_million"})
        else:
            mentions.append({"raw": match[0], "value": value, "unit": "ratio"})
    return mentions


def numeric_checks(answer: str, case: dict) -> list[dict]:
    candidates = amount_candidates(answer, case["language"])
    scales = {row["factor"] for row in candidates if row["unit"] == "USD_million" and "factor" in row}
    checks = []
    used = set()
    for target in case["expected_values"]:
        hit = None
        for i, item in enumerate(candidates):
            if i in used:
                continue
            value, unit = item["value"], item["unit"]
            if target["unit"] == "ratio" and unit == "%":
                value, unit = value / 100, "ratio"
            if target["unit"] == "USD_million" and len(scales) == 1:
                if unit == "monetary_scale":
                    unit = "USD_million"
                elif unit == "ratio" and len(case["expected_values"]) > 1:
                    value, unit = value * next(iter(scales)), "USD_million"
            if unit == target["unit"] and abs(value - Decimal(target["value"])) <= Decimal(target["tolerance"]):
                hit = {"raw": item["raw"], "value": str(value), "unit": unit}
                used.add(i)
                break
        checks.append({"expected": target, "match": hit})
    return checks


def grade_answer(case: dict, result: dict) -> dict:
    status = result["status"]
    if status == "insufficient_evidence":
        return {"verdict": "unjustified_refusal" if case["answerable"] else "correct_refusal"}
    if status != "answered":
        return {"verdict": status if status in {"invalid_citations", "not_run"} else "generation_error"}
    by_id = {p["citation_id"]: p["chunk_id"] for p in result["retrieved_passages"] if p["citation_id"]}
    cited_ids = [by_id[citation["id"]] for citation in result["citations"]]
    proof = evidence(case, cited_ids)
    relevant = {alt["chunk_id"] for group in case["proof_groups"] for alt in group["alternatives"]}
    checks = numeric_checks(result["answer"], case)
    values_correct = bool(checks) and all(check["match"] is not None for check in checks)
    source_complete = proof["all_rank"] is not None
    return {"verdict": "correct" if case["answerable"] and values_correct and source_complete else "incorrect_accepted",
            "values_correct": values_correct if case["answerable"] else None, "numeric_checks": checks,
            "citation_groups_required": proof["groups_required"], "citation_groups_found": proof["groups_found"],
            "citation_complete": source_complete if case["answerable"] else None,
            "citations_relevant": sum(chunk in relevant for chunk in cited_ids), "citations_total": len(cited_ids)}
