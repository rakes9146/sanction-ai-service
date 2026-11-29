"""
explain.py - the written explanation of one result: why a payment was cleared, or why it was not.

WHAT: plain text built by CODE from the facts the graph already has: the payment, each name match with the listed party, the
      attribute comparison (with both values and where ours came from), the score arithmetic, the safety floors, the policy
      limit and the conclusion.
WHY:  an officer or auditor must see exactly why money moved. Code writes it, so the numbers in it are the numbers that decided
      the payment; the model cannot invent or round them.
"""
from __future__ import annotations

from ai_service.checks.attribute_compare import MATCH, MISMATCH, facts_for_hit
from ai_service.checks.scoring import corroboration_factor
from ai_service.llm.prompts import FLOOR_MEANING, RULE_MEANING
from ai_service.models import AiRequestPayload

_VERDICT = {MATCH: "SAME", MISMATCH: "DIFFERENT"}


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
        attributes = [
            {"attribute": label, "listed": entry.get(key) or "not on the list", "ours": ours or "not available",
             "result": _VERDICT.get(row.get(key), "CANNOT COMPARE")}
            for key, label, ours in (("dob", "Date of birth", facts.dob), ("nationality", "Nationality / country", facts.nationality),
                                     ("city", "City", facts.city))
        ]
        listed_ids = ", ".join(f"{i.get('scheme')} {i.get('value')}" for i in entry.get("identifiers") or [])
        our_ids = ", ".join(f"{i.get('type')} {i.get('value')}" for i in facts.identifiers)
        attributes.append({"attribute": "Identifiers", "listed": listed_ids or "not on the list", "ours": our_ids or "not available",
                           "result": _VERDICT.get(row.get("identifiers"), "CANNOT COMPARE")})
        out.append({"hit_id": hit.hit_id, "rule_id": hit.rule_id, "payment_name": hit.original_value or facts.name,
                    "field": hit.field_path, "listed_name": entry.get("name"), "entry": hit.watchlist_entry_id,
                    "similarity": hit.similarity, "source": source, "attributes": attributes, "row": row})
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
    comparisons = name_comparisons(payload, state.get("attribute_table", []))
    groups: dict[tuple, list[dict]] = {}
    for c in comparisons:
        groups.setdefault((c["payment_name"], c["entry"], c["field"]), []).append(c)
    for (name, entry, field), found in groups.items():
        first = found[0]
        lines += ["", "NAME MATCH",
                  f"- Payment name \"{name}\" (field {field}) resembles listed name \"{first['listed_name']}\" (list entry {entry}).",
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

    named = {c["hit_id"] for c in comparisons}
    others = [h for h in payload.alert.hits if h.hit_id not in named]
    if others or state.get("rescreen_hits"):
        lines += ["", "OTHER SCREENING HITS"]
        for h in others:
            value = scores.get(h.hit_id, {}).get("score")
            lines.append(f"- {RULE_MEANING.get(h.rule_id, h.rule_id)} ({h.rule_id}): \"{h.matched_text or h.original_value}\" in "
                         f"{h.field_path}" + (f", score {value:.2f}" if value is not None else ""))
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

    lines += ["", "LIMITS AND POLICY",
              f"- The alert score is the highest hit score: {score:.2f}. Below {limit}: may be cleared; {limit} to {l3_from}: needs the L2 "
              f"pass; {l3_from} or more: L3 officer.",
              "- Safety floors: " + (", ".join(f"{f} ({FLOOR_MEANING.get(f, 'safety floor')})" for f in floors) or "none") + "."]
    if l2 is None:
        if policy_limit_text:
            lines.append(f"- Policy SCP-8.1: {policy_limit_text}")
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


def _factor_reason(row: dict) -> str:
    if row.get("identifiers") == MATCH:
        return "an identifier is the same"
    if row.get("identifiers") == MISMATCH:
        return "an identifier is different"
    values = [row.get(k) for k in ("dob", "nationality", "city", "identifiers")]
    same, different = values.count(MATCH), values.count(MISMATCH)
    if same and different:
        return f"{same} attribute(s) same, {different} different"
    if same:
        return f"{same} attribute(s) same, none different"
    if not different:
        return "nothing to compare"
    return f"{different} attribute(s) different"


def _num(value) -> str:
    return "not reported" if value is None else f"{value:.2f}"

