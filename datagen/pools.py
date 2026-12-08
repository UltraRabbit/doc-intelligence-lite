"""Fictional word pools for the synthetic-document generator (DESIGN.md §4.3).

EVERYTHING here is invented. No real people, real providers, or real identifiers —
names are generic placeholders, phone numbers use the fictional 555 exchange,
emails use the reserved ``.example`` TLD, and IDs are clearly synthetic patterns.
The pools feed ``datagen.generate``; PII drawn from them is always registered in
the ``pii_registry`` table (ground truth for PII evaluation, §4.5/§4.9).
"""

from __future__ import annotations

FIRST_NAMES = [
    "Aaron", "Bianca", "Carlos", "Dana", "Elena", "Farid", "Grace", "Hassan",
    "Ingrid", "Jonas", "Keiko", "Liam", "Maya", "Nolan", "Priya", "Quinn",
    "Rosa", "Stefan", "Tara", "Umar", "Vera", "Wesley", "Xiomara", "Yusuf",
    "Zoe", "Alan", "Bethany", "Cyrus", "Delia", "Emmett", "Fiona", "Gustavo",
    "Helena", "Ivan", "Jasmine", "Karl", "Lena", "Mateo",
]

LAST_NAMES = [
    "Abbott", "Barrera", "Castellanos", "Dunmore", "Eriksen", "Falloon", "Grimaldi",
    "Holloway", "Ibarra", "Jandali", "Kowalski", "Lindqvist", "Moreau", "Nakamura",
    "Osei", "Petrov", "Quintero", "Rasmussen", "Solberg", "Takahashi", "Ueda",
    "Vasquez", "Whitfield", "Yilmaz", "Zimmerman", "Aldridge", "Bhatt", "Carrow",
    "Devereaux", "Ellington", "Fontaine", "Guzman", "Halloran", "Ivanov", "Jindal",
    "Kavanagh",
]

# Fictional provider / facility names (never real institutions).
CLINICS = [
    "Northgate Family Clinic",
    "Lakeview Medical Group",
    "Cedar Point Health Center",
    "Willow Creek Family Practice",
    "Harborview Medical Associates",
    "Prairie Grove Clinic",
    "Summit Ridge Health Partners",
    "Bluestone Primary Care",
]

FACILITIES = [
    "Riverside Community Hospital",
    "Lakeview Medical Center",
    "Summit Ridge Outpatient Center",
    "Cedar Point Imaging & Lab",
    "Prairie Grove Urgent Care",
    "Harborview Diagnostic Center",
    "Northgate Surgical Institute",
    "Willow Creek Rehabilitation Hospital",
]

# Fictional insurer name used as letterhead on generated claim forms.
INSURER_NAME = "BlueRidge Health Insurance (fictional)"

# Plausible ICD-10 codes with matching text (codes themselves are not PII).
ICD10 = [
    ("E11.9", "Type 2 diabetes mellitus without complications"),
    ("I10", "Essential (primary) hypertension"),
    ("J45.909", "Unspecified asthma, uncomplicated"),
    ("M54.5", "Low back pain"),
    ("K21.9", "Gastro-esophageal reflux disease without esophagitis"),
    ("N39.0", "Urinary tract infection, site not specified"),
    ("J06.9", "Acute upper respiratory infection, unspecified"),
    ("F41.1", "Generalized anxiety disorder"),
    ("M17.9", "Osteoarthritis of knee, unspecified"),
    ("E78.5", "Hyperlipidemia, unspecified"),
    ("L30.9", "Dermatitis, unspecified"),
    ("R51.9", "Headache, unspecified"),
    ("K29.7", "Gastritis, unspecified"),
    ("H52.4", "Presbyopia"),
    ("Z00.00", "Encounter for general adult medical examination without abnormal findings"),
]

PROCEDURES = [
    "Complete blood count with differential",
    "Chest X-ray, two views",
    "MRI of the lumbar spine without contrast",
    "Electrocardiogram (ECG) at rest",
    "Physical therapy evaluation, initial",
    "Allergy skin-prick testing, panel",
    "Colonoscopy with biopsy",
    "Echocardiogram, transthoracic",
    "Upper endoscopy with examination",
    "Ultrasound of the abdomen, complete",
]

# (description, min_price, max_price) — unit prices in USD.
LINE_ITEM_CATALOG = [
    ("Office visit, established patient", 120, 180),
    ("Lab panel, comprehensive metabolic", 45, 90),
    ("X-ray, chest 2 views", 80, 150),
    ("Prescription dispensing fee", 10, 25),
    ("Influenza vaccine administration", 20, 35),
    ("Physical therapy session, 30 min", 60, 110),
    ("Specialist consultation, new patient", 150, 260),
    ("ECG with interpretation and report", 70, 130),
    ("Blood draw, venipuncture", 15, 30),
    ("Follow-up telephone consultation", 25, 45),
]

STREET_NAMES = [
    "Maple Avenue", "Cedar Street", "Birchwood Lane", "Harbor Road",
    "Meadow Court", "Summit Drive", "Willow Bend", "Granite Way",
    "Foxglove Terrace", "Old Mill Road",
]

CITIES = [
    "Ashford", "Riverbend", "Kingsport", "Elmhurst", "Northfield",
    "Stonegate", "Fairview", "Clearwater",
]

# Free-text note templates for DIAGNOSIS_SUMMARY notes / procedure descriptions.
# Placeholders are filled with pool PII — those occurrences are registered too.
NOTE_TEMPLATES_PLAIN = [
    "Patient reports symptoms began gradually; advised to follow up within two weeks.",
    "Patient tolerated the procedure well; no immediate complications noted.",
    "Medication list updated; patient advised to complete the full course.",
    "Vitals stable at time of visit; weight unchanged from last review.",
    "Patient counseled on lifestyle modifications; written materials provided.",
]

# Templates that embed PII (phone / name / email) — the "PII in free text" edge case.
NOTE_TEMPLATES_PII = [
    "Patient called the office at {phone} to confirm the appointment schedule.",
    "Guardian {name} accompanied the patient to the visit and signed the consent form.",
    "Results will be forwarded to the primary care provider; direct questions to {email}.",
    "Front desk reached the patient at {phone} regarding outstanding balance.",
    "Record correction request received from {name} on file; verified against {email}.",
]
