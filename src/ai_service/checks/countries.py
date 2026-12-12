"""
countries.py - turn the free-text country of a listed address ("Muscat, Oman", "Burma") into an ISO-2 code.

WHAT: a small name -> code table (names and the spellings the OFAC / UN lists use) and one function, `country_in_place`.
WHY:  the payment gives a country CODE (CA); the lists give free text. To compare them code needs the listed country as a code.
      A name that is not in the table gives None, and None always means "cannot tell", never "different".
"""
from __future__ import annotations

from typing import Optional

_NAMES = {
    "AF": ["AFGHANISTAN"], "AL": ["ALBANIA"], "DZ": ["ALGERIA"], "AO": ["ANGOLA"], "AR": ["ARGENTINA"], "AM": ["ARMENIA"],
    "AU": ["AUSTRALIA"], "AT": ["AUSTRIA"], "AZ": ["AZERBAIJAN"], "BH": ["BAHRAIN"], "BD": ["BANGLADESH"], "BY": ["BELARUS"],
    "BE": ["BELGIUM"], "BA": ["BOSNIA AND HERZEGOVINA", "BOSNIA HERZEGOVINA"], "BR": ["BRAZIL"], "BG": ["BULGARIA"],
    "KH": ["CAMBODIA"], "CM": ["CAMEROON"], "CA": ["CANADA"], "TD": ["CHAD"], "CL": ["CHILE"], "CN": ["CHINA", "PEOPLES REPUBLIC OF CHINA"],
    "CO": ["COLOMBIA"], "CD": ["CONGO DEMOCRATIC REPUBLIC OF THE", "DEMOCRATIC REPUBLIC OF THE CONGO", "DRC"], "CG": ["CONGO"],
    "CU": ["CUBA"], "CY": ["CYPRUS"], "CZ": ["CZECH REPUBLIC", "CZECHIA"], "DK": ["DENMARK"], "EG": ["EGYPT"], "ER": ["ERITREA"],
    "ET": ["ETHIOPIA"], "FI": ["FINLAND"], "FR": ["FRANCE"], "GE": ["GEORGIA"], "DE": ["GERMANY"], "GH": ["GHANA"], "GR": ["GREECE"],
    "HK": ["HONG KONG"], "HU": ["HUNGARY"], "IN": ["INDIA"], "ID": ["INDONESIA"], "IR": ["IRAN", "IRAN ISLAMIC REPUBLIC OF", "ISLAMIC REPUBLIC OF IRAN"],
    "IQ": ["IRAQ"], "IE": ["IRELAND"], "IL": ["ISRAEL"], "IT": ["ITALY"], "JP": ["JAPAN"], "JO": ["JORDAN"], "KZ": ["KAZAKHSTAN"],
    "KE": ["KENYA"], "KP": ["NORTH KOREA", "KOREA NORTH", "DEMOCRATIC PEOPLES REPUBLIC OF KOREA"], "KR": ["SOUTH KOREA", "KOREA SOUTH", "REPUBLIC OF KOREA"],
    "KW": ["KUWAIT"], "KG": ["KYRGYZSTAN"], "LA": ["LAOS", "LAO PEOPLES DEMOCRATIC REPUBLIC"], "LB": ["LEBANON"], "LY": ["LIBYA"],
    "MY": ["MALAYSIA"], "ML": ["MALI"], "MM": ["BURMA", "MYANMAR", "MYANMAR BURMA", "BURMA MYANMAR"], "MX": ["MEXICO"], "MA": ["MOROCCO"],
    "NP": ["NEPAL"], "NL": ["NETHERLANDS"], "NZ": ["NEW ZEALAND"], "NI": ["NICARAGUA"], "NE": ["NIGER"], "NG": ["NIGERIA"], "NO": ["NORWAY"],
    "OM": ["OMAN"], "PK": ["PAKISTAN"], "PS": ["PALESTINE", "WEST BANK", "GAZA", "GAZA STRIP"], "PA": ["PANAMA"], "PH": ["PHILIPPINES"],
    "PL": ["POLAND"], "PT": ["PORTUGAL"], "QA": ["QATAR"], "RO": ["ROMANIA"], "RU": ["RUSSIA", "RUSSIAN FEDERATION"], "SA": ["SAUDI ARABIA"],
    "SN": ["SENEGAL"], "RS": ["SERBIA"], "SG": ["SINGAPORE"], "SK": ["SLOVAKIA"], "SO": ["SOMALIA"], "ZA": ["SOUTH AFRICA"],
    "SS": ["SOUTH SUDAN"], "ES": ["SPAIN"], "LK": ["SRI LANKA"], "SD": ["SUDAN"], "SE": ["SWEDEN"], "CH": ["SWITZERLAND"],
    "SY": ["SYRIA", "SYRIAN ARAB REPUBLIC"], "TW": ["TAIWAN"], "TJ": ["TAJIKISTAN"], "TZ": ["TANZANIA"], "TH": ["THAILAND"],
    "TN": ["TUNISIA"], "TR": ["TURKEY", "TURKIYE"], "TM": ["TURKMENISTAN"], "UG": ["UGANDA"], "UA": ["UKRAINE"],
    "AE": ["UNITED ARAB EMIRATES", "UAE"], "GB": ["UNITED KINGDOM", "UK", "ENGLAND"], "US": ["UNITED STATES", "UNITED STATES OF AMERICA", "USA"],
    "UZ": ["UZBEKISTAN"], "VE": ["VENEZUELA"], "VN": ["VIETNAM", "VIET NAM"], "YE": ["YEMEN"], "ZW": ["ZIMBABWE"],
}


def _norm(value) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(value or "").upper()).split())


_CODE_BY_NAME = {_norm(name): code for code, names in _NAMES.items() for name in names}


def country_code(name) -> Optional[str]:
    """The ISO-2 code of a country written as a word or words ("Oman", "Syrian Arab Republic"), else None."""
    return _CODE_BY_NAME.get(_norm(name))


def country_in_place(place) -> Optional[str]:
    """The country of a listed address: the whole text, or its last comma-separated part ("Muscat, Oman" -> OM). None = unknown."""
    text = str(place or "")
    return country_code(text) or country_code(text.split(",")[-1])
