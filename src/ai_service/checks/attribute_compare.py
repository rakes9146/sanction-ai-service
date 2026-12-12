"""
attribute_compare.py - PA-02 "structured attribute compare".

WHAT: for every NAME hit, compare what we know about the party in the payment with the listed party: date of birth,
      nationality, city, identifiers. Each comparison gives MATCH, MISMATCH or UNKNOWN.
WHY:  a name that looks like a listed name is only dangerous if the other facts fit too. This is CODE, not AI.

A MISMATCH lowers the score and can release money, so it is given only when it is certain:
    date of birth   our date falls outside EVERY listed date, year or range, and all of them could be read
    nationality     our CUSTOMER record's nationality differs from every listed nationality / citizenship
    city            never (the lists give free-text addresses, which are not complete)
    country         the country in the payment address is none of the listed countries, and every listed one could be read
                    (BA decision: WEAK evidence, one attribute in the score table; never counted together with nationality)
    identifiers     never (the lists do not hold every identifier a party owns)
Everything else is UNKNOWN. The country in a payment address is not a nationality.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ai_service.checks.countries import country_code, country_in_place
from ai_service.checks.dates import overlap, period

MATCH, MISMATCH, UNKNOWN = "MATCH", "MISMATCH", "UNKNOWN"
COUNTRY_CODE_LENGTH = 2
MIN_LISTED_CITY_LENGTH = 4      # a listed city shorter than this is too easy to find inside an address by chance


@dataclass
class PartyFacts:
    """What the payment (or our customer record) says about the party behind a hit."""

    name: str = ""
    dob: Optional[str] = None
    nationality: Optional[str] = None
    city: Optional[str] = None
    country: Optional[str] = None                           # ISO-2 code written in the payment address (weak evidence, see compare_country)
    address_text: Optional[str] = None                      # street lines and city of the payment address, in one text
    identifiers: list[dict] = field(default_factory=list)   # [{"type": "PASSPORT", "value": "Z123"}]
    from_customer: bool = False                             # True: taken from our customer record, not just the payment


def _clean(value) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())


def _words(value) -> str:
    """Upper-case words separated by single spaces."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(value or "").upper()).split())


def compare_dob(listed: list[str], ours: Optional[str], circa_margin_years: int) -> str:
    """MATCH if our date can be any listed one; MISMATCH only if it certainly is none of them."""
    mine = period(ours, circa_margin_years)
    if mine is None or not listed:
        return UNKNOWN
    periods = [period(value, circa_margin_years) for value in listed]
    if any(p is not None and overlap(p, mine) for p in periods):
        return MATCH
    return UNKNOWN if any(p is None for p in periods) else MISMATCH


def compare_nationality(listed: list[str], ours: Optional[str]) -> str:
    """Country codes. A listed value that is not a code (a region name) cannot rule a party out."""
    mine = _clean(ours)
    values = [_clean(v) for v in listed if _clean(v)]
    if not mine or not values:
        return UNKNOWN
    if mine in values:
        return MATCH
    comparable = len(mine) == COUNTRY_CODE_LENGTH and all(len(v) == COUNTRY_CODE_LENGTH for v in values)
    return MISMATCH if comparable else UNKNOWN


def compare_city(places: list[str], ours: Optional[str], address_text: Optional[str] = None) -> str:
    """
    MATCH if our city is named in a listed city or address, or a listed city is named in our whole address text
    (an MT103 field 59 without a postcode gives no separate city, only address lines). Else UNKNOWN.
    """
    mine = _words(ours)
    if mine and any(f" {mine} " in f" {_words(place)} " for place in places):
        return MATCH
    ours_all = f" {_words(address_text)} "
    for place in places:
        listed_city = _words(str(place).split(",")[0])
        if len(listed_city) >= MIN_LISTED_CITY_LENGTH and f" {listed_city} " in ours_all:
            return MATCH
    return UNKNOWN


def compare_country(listed_nationalities: list[str], places: list[str], ours: Optional[str]) -> str:
    """
    The country written in the payment's address against every country the list gives (nationality codes and the country of
    each listed address). WEAK evidence: where the party lives is not who the party is, so the score table counts it as one
    attribute and nothing more.
      MATCH     our country is one of the listed countries
      MISMATCH  it is none of them AND every listed nationality / address could be turned into a country
      UNKNOWN   no country in the payment, nothing listed, or some listed place could not be read as a country
    """
    mine = _clean(ours)
    if len(mine) != COUNTRY_CODE_LENGTH:
        return UNKNOWN
    codes: set[str] = set()
    unreadable = False
    for value in listed_nationalities:
        code = _clean(value) if len(_clean(value)) == COUNTRY_CODE_LENGTH else country_code(value)
        if code:
            codes.add(code)
        else:
            unreadable = True
    for place in places:
        code = country_in_place(place)
        if code:
            codes.add(code)
        else:
            unreadable = True
    if mine in codes:
        return MATCH
    return MISMATCH if codes and not unreadable else UNKNOWN


def compare_identifiers(listed: list[dict], ours: list[dict]) -> str:
    """Listed {"scheme", "value"}, ours {"type", "value"}. The same value is a MATCH, anything else is UNKNOWN."""
    values = {_clean(i.get("value")) for i in listed or []} - {""}
    return MATCH if any(_clean(o.get("value")) in values for o in ours or []) else UNKNOWN


def listed_values(entry: dict, many: str, one: str) -> list[str]:
    """All listed values of an attribute: the list field when present, else the single field."""
    values = entry.get(many) or ([entry[one]] if entry.get(one) else [])
    return [str(v) for v in values if v]


def listed_places(entry: dict) -> list[str]:
    return [str(v) for v in [entry.get("city"), *(entry.get("addresses") or [])] if v]


def compare_attributes(listed_entry: dict, facts: PartyFacts, circa_margin_years: int) -> dict:
    """The attribute row for one hit: {"dob": ..., "nationality": ..., "city": ..., "country": ..., "identifiers": ...}."""
    listed_nationalities = listed_values(listed_entry, "nationalities", "nationality")
    nationality = compare_nationality(listed_nationalities, facts.nationality)
    # the country of the address is only used when our CUSTOMER nationality could not be compared: it is the same signal,
    # so it must never be counted twice
    country = (compare_country(listed_nationalities, listed_places(listed_entry), facts.country)
               if nationality == UNKNOWN else UNKNOWN)
    return {
        "dob": compare_dob(listed_values(listed_entry, "dobs", "dob"), facts.dob, circa_margin_years),
        "nationality": nationality,
        "city": compare_city(listed_places(listed_entry), facts.city, facts.address_text),
        "country": country,
        "identifiers": compare_identifiers(listed_entry.get("identifiers") or [], facts.identifiers),
    }


def facts_for_hit(hit_field_id: Optional[str], parsed_message: dict, customers: list[dict]) -> PartyFacts:
    """
    Find out who the hit is about, using only data that is already in the request.
      1. the hit points at a field (f3); the field has a role (CREDITOR)
      2. the message has a party with that role: its address gives city and country, its identifiers give DOB / ids
      3. if that party is one of OUR customers (same name), its customer record is more reliable: it wins
    Only a customer record gives a nationality; the country of an address is not one.
    """
    role = None
    for f in parsed_message.get("screenable_fields", []):
        if f.get("field_id") == hit_field_id:
            role = f.get("role")
    party = next((p for p in parsed_message.get("parties", []) if p.get("role") == role), None)
    if party is None:
        return PartyFacts()
    address = party.get("address") or {}
    ids = party.get("identifiers") or []
    facts = PartyFacts(
        name=party.get("name") or "",
        dob=next((i.get("value") for i in ids if i.get("type") == "DOB"), None),
        city=address.get("city"),
        country=address.get("country"),
        address_text=", ".join(str(v) for v in [*(address.get("lines") or []), address.get("city")] if v) or None,
        identifiers=[i for i in ids if i.get("type") not in ("DOB", "PLACE_OF_BIRTH", "COUNTRY_OF_BIRTH", "ADDITIONAL")],
    )
    customer = next((c for c in customers if c.get("found") and _clean(c.get("name")) and _clean(c.get("name")) == _clean(facts.name)), None)
    if customer is not None:
        facts = PartyFacts(
            name=facts.name,
            dob=customer.get("dob") or facts.dob,
            nationality=customer.get("nationality"),
            city=customer.get("city") or facts.city,
            country=customer.get("country") or facts.country,
            address_text=facts.address_text,
            identifiers=[{"type": i.get("scheme") or i.get("type"), "value": i.get("value")}
                         for i in customer.get("identifiers") or []] or facts.identifiers,
            from_customer=True,
        )
    return facts
