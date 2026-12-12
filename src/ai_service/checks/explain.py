"""
explain.py - the written explanation of one result: why a payment was cleared, or why it was not.

WHAT: plain text built by CODE from the facts the graph already has: the payment, each name match with the listed party, the
      attribute comparison (with both values and where ours came from), the score arithmetic, the safety floors, the policy
      limit and the conclusion.
WHY:  an officer or auditor must see exactly why money moved. Code writes it, so the numbers in it are the numbers that decided
      the payment; the model cannot invent or round them.
"""
from __future__ import annotations

from ai_service.checks.attribute_compare import MATCH, MISMATCH, facts_for_hit, listed_places, listed_values
from ai_service.checks.countries import country_in_place
from ai_service.checks.scoring import corroboration_factor
from ai_service.llm.prompts import FLOOR_MEANING, RULE_MEANING
from ai_service.models import AiRequestPayload

_VERDICT = {MATCH: "SAME", MISMATCH: "DIFFERENT"}


def payment_summary(payload: AiRequestPayload) -> dict:
    """What the message itself says: format, amount, currency and each party's city and country. Read by code, so the model
    never has to guess a fact (for example "the amount is not provided") that is in the message."""
    parsed = payload.untrusted_message.get("parsed_message") or {}
    amount = parsed.get("amount") or {}
    parties = []
    for p in parsed.get("parties", []):
        address = p.get("address") or {}
        parties.append({"role": p.get("role"), "name": p.get("name"), "city": address.get("city"), "country": address.get("country")})
    return {"format": payload.format, "amount": amount.get("value"), "currency": amount.get("currency"), "parties": parties}


def name_comparisons(payload: AiRequestPayload, attribute_table: list[dict]) -> list[dict]:
    """One entry per name hit: the listed party, our party, and each attribute with both values and the result."""
    parsed = payload.untrusted_message.get("parsed_message") or {}
    customers = payload.known_customers()
    rows = {r["hit_id"]: r for r in attribute_table}
    out = []
    for hit in payload.alert.hits:
        row = rows.get(hit.hit_id)
        if row is None:
            continue
        facts = facts_for_hit(hit.field_id, parsed, customers)
        entry = hit.list_entry or {}
        source = "our customer record" if facts.from_customer else "the address and details written in the payment"
        listed = {"dob": listed_values(entry, "dobs", "dob"), "nationality": listed_values(entry, "nationalities", "nationality"),
                  "city": listed_places(entry)}
        listed_countries = sorted({c for c in (country_in_place(p) for p in listed["city"]) if c}
                                  | {v.upper() for v in listed["nationality"] if len(v) == 2})
        attributes = [
            {"attribute": label, "listed": _some(listed[key]) or "not on the list", "ours": ours or "not available",
             "result": _result(row.get(key), bool(listed[key]), bool(ours))}
            for key, label, ours in (("dob", "Date of birth", facts.dob), ("nationality", "Nationality", facts.nationality),
                                     ("city", "City / address", facts.city or facts.address_text))
        ]
        attributes.append({"attribute": "Country (weak evidence)", "listed": ", ".join(listed_countries) or "not on the list",
                           "ours": facts.country or "not available",
                           "result": _result(row.get("country"), bool(listed_countries), bool(facts.country))})
        listed_ids = ", ".join(f"{i.get('scheme')} {i.get('value')}" for i in entry.get("identifiers") or [])
        our_ids = ", ".join(f"{i.get('type')} {i.get('value')}" for i in facts.identifiers)
        attributes.append({"attribute": "Identifiers", "listed": listed_ids or "not on the list", "ours": our_ids or "not available",
                           "result": _result(row.get("identifiers"), bool(listed_ids), bool(our_ids))})
        out.append({"hit_id": hit.hit_id, "rule_id": hit.rule_id, "payment_name": hit.original_value or facts.name,
                    "field": hit.field_path, "listed_name": entry.get("name"), "entry": hit.watchlist_entry_id,
                    "similarity": hit.similarity, "source": source, "attributes": attributes, "row": row,
                    "label": list_label(hit), "matched_name": hit.listed_name, "matched_kind": hit.listed_name_kind,
                    "programs": entry.get("programs") or []})
    return out


def explain(state: dict, rules, route: str, policy_limit_text: str | None) -> str:
    """The explanation of one completed result. `route` is AUTO_CLEARED or L3."""
    payload: AiRequestPayload = state["request"]
    parsed = payload.untrusted_message.get("parsed_message") or {}
    scoring = rules.scoring
    limit, l3_from = scoring["bands"]["auto_clear_below"], scoring["bands"]["l3_from"]
    score = state.get("alert_score") or 0.0
    floors = state.get("floors") or []
    l2 = state.get("l2")
    cleared = route == "AUTO_CLEARED"
    level = "L2" if l2 is not None else "L1"

    lines = ["DECISION"]
    if cleared:
        lines.append(f"Released automatically by AI {level}. Alert score {score:.2f} (limit for an automatic clear: below {limit}). "
                     f"Safety floors: {', '.join(floors) or 'none'}.")
    else:
        lines.append(f"Not cleared: sent to the L3 officer. Alert score {score:.2f}. Safety floors: {', '.join(floors) or 'none'}.")

    lines += ["", "PAYMENT"]
    amount = parsed.get("amount") or {}
    lines.append(f"- {payload.format or '?'} {amount.get('value', '?')} {amount.get('currency', '')}".rstrip())
    for party in parsed.get("parties", []):
        address = party.get("address") or {}
        place = ", ".join(str(v) for v in (address.get("city"), address.get("country")) if v)
        lines.append(f"- {str(party.get('role', '')).title()}: {party.get('name')}" + (f" ({place})" if place else ""))
    for text in parsed.get("free_text", []):
        if text.get("value"):
            lines.append(f"- Payment text: \"{text['value']}\"")

    scores = {s["hit_id"]: s for s in state.get("hit_scores", [])}
    discarded = {d["hit_id"]: d for d in state.get("discarded_hits", [])}
    all_comparisons = name_comparisons(payload, state.get("attribute_table", []))
    comparisons = [c for c in all_comparisons if c["hit_id"] not in discarded]       # a discarded hit is not a match: listed apart below
    groups: dict[tuple, list[dict]] = {}
    for c in comparisons:
        groups.setdefault((c["payment_name"], c["entry"], c["field"]), []).append(c)
    limit_shown = scoring["limits"]["matches_explained"]
    ranked = sorted(groups.items(), key=lambda g: -max(scores.get(c["hit_id"], {}).get("score", 0.0) for c in g[1]))
    for (name, entry, field), found in ranked[:limit_shown]:
        first = found[0]
        also = (f" Matched on the {str(first['matched_kind']).lower().replace('_', ' ')} \"{first['matched_name']}\"."
                if first["matched_name"] and first["matched_name"] != first["listed_name"] else "")
        programs = f" Programs: {', '.join(first['programs'])}." if first["programs"] else ""
        lines += ["", "NAME MATCH",
                  f"- Payment name \"{name}\" (field {field}) resembles listed name \"{first['listed_name']}\" "
                  f"({first['label']}).{also}{programs}",
                  "- Found by: " + "; ".join(f"{RULE_MEANING.get(c['rule_id'], c['rule_id'])} ({c['rule_id']}), "
                                             f"name similarity {_num(c['similarity'])}" for c in found) + ".",
                  f"- Comparison with the listed party, using {first['source']}:"]
        lines += [f"    {a['attribute']}: listed {a['listed']} | this party {a['ours']} -> {a['result']}" for a in first["attributes"]]
        for c in found:
            hit = scores.get(c["hit_id"])
            if hit is None:
                continue
            factor = corroboration_factor(c["row"], scoring)
            used = hit["score"] / factor if factor else 0.0
            rescored = c["similarity"] is not None and abs(used - c["similarity"]) >= 0.01
            note = " (re-scored by comparing given name with given name and family name with family name)" if rescored else ""
            lines.append(f"- Score for {c['rule_id']}: similarity {used:.2f}{note} x {factor:.2f} ({_factor_reason(c['row'])}) = {hit['score']:.2f}")
        if cleared and "address" in first["source"]:
            lines.append("- Note: country and city above come from the payment itself; no customer record confirmed them.")

    if len(ranked) > limit_shown:
        lines += ["", f"{len(ranked) - limit_shown} more name matches with lower scores are not written out."]

    if discarded:
        lines += ["", f"NAME HITS DISCARDED AFTER THE NAME PARTS WERE COMPARED ({len(discarded)}) - not matches, not scored"]
        for c in all_comparisons:
            if c["hit_id"] in discarded:
                lines.append(f"- {c['rule_id']}: \"{c['payment_name']}\" vs listed \"{c['listed_name']}\" ({c['label']}): "
                             f"{discarded[c['hit_id']]['reason']}")

    named = {c["hit_id"] for c in all_comparisons}
    others = [h for h in payload.alert.hits if h.hit_id not in named]
    if others or state.get("rescreen_hits"):
        lines += ["", "OTHER SCREENING HITS"]
        for h in others:
            value = scores.get(h.hit_id, {}).get("score")
            lines.append(f"- {RULE_MEANING.get(h.rule_id, h.rule_id)} ({h.rule_id}): \"{h.matched_text or h.original_value}\" in "
                         f"{h.field_path}" + (f", {list_label(h)}" if h.list_source else "")
                         + (f", score {value:.2f}" if value is not None else ""))
        for h in state.get("rescreen_hits", []):
            lines.append(f"- Found again after the AI read the text: {h.get('rule_id')} \"{h.get('matched_text') or h.get('original_value')}\"")

    l1 = state.get("l1")
    lines += ["", "AI READING OF THE PAYMENT TEXT (L1)"]
    if not state.get("l1_plan"):
        lines.append("- No question needed the model; code scored the hits alone.")
    else:
        lines.append(f"- Questions asked: {', '.join(state['l1_plan'])}.")
        if l1 is not None:
            lines.append(f"- Attempt to manipulate the screening: {'YES' if l1.manipulation else 'none found'}.")
            for p in l1.party_types:
                lines.append(f"- \"{p.subject}\" read as {p.label} (quote: \"{p.evidence}\").")
            if l1.concealment and l1.concealment.label not in ("NONE", "UNKNOWN"):
                lines.append(f"- Concealment: {l1.concealment.label}.")
            if l1.goods and l1.goods.dual_use_candidate:
                lines.append("- Possible dual-use goods.")
        if state.get("dropped_evidence"):
            lines.append(f"- {len(state['dropped_evidence'])} answer(s) ignored because their quote is not in the payment.")

    if state.get("related_parties"):
        lines += ["", "SIMILAR LISTED NAMES (watchlist search; suggestions, not matches)"]
        lines += [f"- \"{r['searched']}\" is similar to \"{r['matched_name']}\" ({r.get('source')} record {r['record_id']}, "
                  f"listed as \"{r['listed_name']}\"), spelling similarity {r['similarity']:.2f}" for r in state["related_parties"]]
    live_entries = {h.watchlist_entry_id for h in payload.alert.hits if h.hit_id not in discarded and h.watchlist_entry_id}
    links = [k for k in state.get("linked_parties", []) if k.get("from_record_id") in live_entries]     # only for hits that still count
    if links:
        lines += ["", "PUBLISHED LINKS OF THE LISTED PARTIES"]
        lines += [f"- {k.get('from_name')} - {k.get('relationship')} - {k.get('to_name')} ({k.get('to_record_id')})" for k in links]

    lines += ["", "LIMITS AND POLICY",
              f"- The alert score is the highest hit score: {score:.2f}. Below {limit}: may be cleared; {limit} to {l3_from}: needs the L2 "
              f"pass; {l3_from} or more: L3 officer.",
              "- Safety floors: " + (", ".join(f"{f} ({FLOOR_MEANING.get(f, 'safety floor')})" for f in floors) or "none") + "."]
    if l2 is None:
        if policy_limit_text:
            lines.append(f"- Policy {rules.scoring['policy']['clear_limit_clause']}: {policy_limit_text}")
        lines.append("- No policy search or L2 reasoning was run: score and floors already allow the clear.")
    else:
        texts = {c["clause_id"]: c["text"] for c in state.get("clauses", [])}
        lines += [f"- Policy {c}: {texts.get(c, 'not among the clauses shown to the model')}" for c in l2.cited_clause_ids]

    lines += ["", "CONCLUSION"]
    if cleared:
        why = [f"the highest score {score:.2f} is below {limit}", "no safety floor applies"]
        if comparisons:
            differs = sorted({a["attribute"].lower() for c in comparisons for a in c["attributes"] if a["result"] == "DIFFERENT"})
            if differs:
                why.insert(0, f"the party differs from the listed party in {', '.join(differs)}")
        lines.append("Released because " + "; ".join(why) + ".")
    else:
        blocked = (state.get("gate") or {}).get("clear_blocked_by") or []
        lines.append("Not released because: " + ("; ".join(blocked) if blocked else "the score or a safety floor requires a person") + ".")
    return "\n".join(lines)


def _result(verdict: str | None, listed_has_value: bool, ours_has_value: bool) -> str:
    """SAME / DIFFERENT when code is certain. When both sides have a value but the difference proves nothing (a free-text
    address is incomplete, a country is not a nationality) say so: it is not the same as having nothing to compare."""
    if verdict in _VERDICT:
        return _VERDICT[verdict]
    if listed_has_value and ours_has_value:
        return "DIFFERENT, NOT CONCLUSIVE (no effect on the score)"
    return "CANNOT COMPARE"


def _factor_reason(row: dict) -> str:
    if row.get("identifiers") == MATCH:
        return "an identifier is the same"
    if row.get("identifiers") == MISMATCH:
        return "an identifier is different"
    values = [row.get(k) for k in ("dob", "nationality", "city", "country", "identifiers")]
    same, different = values.count(MATCH), values.count(MISMATCH)
    if same and different:
        return f"{same} attribute(s) same, {different} different"
    if same:
        return f"{same} attribute(s) same, none different"
    if not different:
        return "nothing could be confirmed or ruled out"
    return f"{different} attribute(s) different"


def list_label(hit) -> str:
    """How a reviewer finds the listed party: "OFAC 2674", "UN QDi.001", else the internal entry id."""
    if hit.list_source and hit.list_reference:
        return f"{hit.list_source} {hit.list_reference}"
    return f"list entry {hit.watchlist_entry_id}"


def _some(values: list[str], limit: int = 5) -> str:
    more = f" (+{len(values) - limit} more)" if len(values) > limit else ""
    return "; ".join(values[:limit]) + more


def _num(value) -> str:
    return "not reported" if value is None else f"{value:.2f}"

