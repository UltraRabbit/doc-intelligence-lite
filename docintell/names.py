"""Fictional-name dictionary for the PII RULE channel (DESIGN.md §4.5).

Intentionally a *subset-style* dictionary: a small pool of common fictional
names/words, **disjoint from and smaller than the datagen word pools**
(``datagen/pools.py``). Importing the datagen pools here would be cheating —
the whole point of the dictionary is that the rule channel is imperfect, so the
LLM redaction channel demonstrably adds value (union merge, §4.5). The
zero-leak assertion (``pii.assert_no_leak``) is the enforcement primitive.

Everything here is invented. No real persons; ``example``-TLD-style placeholders
only. Used by ``docintell.pii`` to build the NAME regex channel.
"""

from __future__ import annotations

# Common fictional first names (disjoint from datagen.pools.FIRST_NAMES).
FIRST_NAMES = [
    "Alice", "Amy", "Ben", "Bob", "Carol", "Chris", "Diana", "David",
    "Eric", "Frank", "Gina", "George", "Helen", "Henry", "Isabella", "Jack",
    "Julia", "Karen", "Larry", "Mark", "Nancy", "Oscar", "Peter", "Rachel",
    "Sam", "Tom", "Victoria", "Walter",
]

# Common fictional surnames (disjoint from datagen.pools.LAST_NAMES).
LAST_NAMES = [
    "Adams", "Brown", "Campbell", "Evans", "Green", "Jones", "King", "Lewis",
    "Mitchell", "Nelson", "Perez", "Phillips", "Richardson", "Roberts", "Scott",
    "Smith", "Thomas", "Walker", "Wright", "Young",
]

# NOTE (M4.5): the ``PROVIDER_TITLES`` constant (``Dr.``/``NP``/``PA``) was
# removed together with the rule channel's provider-title pattern — provider/
# facility names are business data (§4.2 extraction targets), not patient PII
# (see docintell/pii.py module docstring).

# Street-suffix words and city names for the ADDRESS regex. Generic suffixes
# (not the datagen street pool) + obviously fictional Simpsons-style cities.
STREET_SUFFIXES = [
    "Avenue", "Ave", "Street", "St", "Lane", "LN", "Road", "Rd", "Court", "CT",
    "Drive", "DR", "Way", "Terrace", "Boulevard", "BLVD", "Place", "PL",
    "Circle", "CR",
]
CITIES = [
    "Springfield", "Riverside", "Franklin", "Clinton", "Ogdenville",
    "Shelbyville", "Hill Valley", "Pumpkinville", "North Hagerstown",
]
