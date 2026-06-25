"""
parser.py
Structured field extraction from validated OCR blocks.

Contract
--------
• Returns None for any field that cannot be found with sufficient confidence.
• Each returned field carries a FieldConfidence record so the caller
  can decide what to do (surface to user, reject, request re-upload).
• Only fields that physically exist on the physical document are modelled.

Fields per document (derived from real Nepali government documents):
────────────────────────────────────────────────────────────────────
Citizenship (front Devanagari + back English):
    document_number, full_name, dob, gender, birth_place, permanent_address

PAN Card:
    document_number (9-digit), full_name, father_name, address, dob

Driving License:
    document_number, blood_group, full_name, address,
    license_office, dob, father_name, citizenship_no,
    issue_date, expiry_date, category
    (passport_no and contact_no are present on the card but are
     optional — blanks are common; they are extracted opportunistically)
"""

"""
COnfidence for the text is coming from the OCR Paddle using its own model. 
Layout value is coming from the hardcode that we have assigned in below part like how the ocr extracted data from the document

LS_REGEX_DIRECT   = 1.00   # regex matched inline in raw text
LS_LABEL_RIGHT    = 0.90   # value found to the RIGHT of its label block
LS_LABEL_BELOW    = 0.75   # value found BELOW its label block
LS_HEURISTIC      = 0.60   # weak positional heuristic, no label anchor


"""


import re
import logging
from typing import Any

from app.ml.ocr.extractor import OCRBlock, FieldConfidence

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Layout score constants
# Represent HOW the value was located — used in FieldConfidence.layout_score
# ─────────────────────────────────────────────────────────────────────────────

LS_REGEX_DIRECT   = 1.00   # regex matched inline in raw text
LS_LABEL_RIGHT    = 0.90   # value found to the RIGHT of its label block
LS_LABEL_BELOW    = 0.75   # value found BELOW its label block
LS_HEURISTIC      = 0.60   # weak positional heuristic, no label anchor


# ─────────────────────────────────────────────────────────────────────────────
# Return type
# ─────────────────────────────────────────────────────────────────────────────

class ParseResult:
    """
    Structured output of one document parse.

    fields:
        dict field_name → cleaned value (str) or None if not found.
    field_confidences:
        dict field_name → FieldConfidence.  Present even for None fields
        so the caller can log exactly why a field was not extracted.
    document_confidence:
        Harmonic mean of final_scores of all *found* fields.
        Harmonic mean penalises any single weak field more harshly than
        arithmetic mean — better indicator of overall document quality.
    """
    __slots__ = ("document_type", "fields", "field_confidences", "document_confidence", "raw_text")

    def __init__(
        self,
        document_type:       str,
        fields:              dict[str, str | None],
        field_confidences:   dict[str, FieldConfidence],
        raw_text:            str,
    ):
        self.document_type     = document_type
        self.fields            = fields
        self.field_confidences = field_confidences
        self.raw_text          = raw_text
        self.document_confidence = _harmonic_confidence(field_confidences)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_type":       self.document_type,
            "fields":              self.fields,
            "document_confidence": round(self.document_confidence, 4),
            "field_confidences": {
                k: {
                    "ocr_score":    v.ocr_score,
                    "layout_score": v.layout_score,
                    "final_score":  v.final_score,
                }
                for k, v in self.field_confidences.items()
            },
            "raw_text": self.raw_text,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Confidence helpers
# ─────────────────────────────────────────────────────────────────────────────

def _harmonic_confidence(fc_map: dict[str, FieldConfidence]) -> float:
    """
    Harmonic mean of final_scores for found fields.
    A single 0-score field drives the whole result to 0 — intentional.
    """
    scores = [fc.final_score for fc in fc_map.values() if fc.final_score > 0]
    if not scores:
        return 0.0
    return len(scores) / sum(1.0 / s for s in scores)


def _block_conf(blocks: list[OCRBlock]) -> float:
    """Minimum block confidence — pessimistic, correct for ID fields."""
    return min(b.confidence for b in blocks) if blocks else 0.0


def _fc(
    name:         str,
    value:        str,
    blocks:       list[OCRBlock],
    layout_score: float,
) -> FieldConfidence:
    """Shorthand FieldConfidence constructor."""
    ocr = _block_conf(blocks)
    return FieldConfidence(
        field_name=name,
        raw_value=value,
        ocr_score=round(ocr, 4),
        layout_score=round(layout_score, 4),
        final_score=round(ocr * layout_score, 4),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Spatial value finder
# ─────────────────────────────────────────────────────────────────────────────

def _find_value_after_label(
    blocks:         list[OCRBlock],
    label_keywords: list[str],
    max_x_gap:      float = 420,
    max_y_gap:      float = 22,
) -> tuple[str | None, list[OCRBlock], float]:
    """
    Search for a value adjacent to a label keyword block.

    Returns
    -------
    (value, source_blocks, layout_score)
    value is None if nothing found.
    layout_score is LS_LABEL_RIGHT or LS_LABEL_BELOW.
    """
    lkw_lower = [k.lower() for k in label_keywords]

    for block in blocks:
        block_lower = block.text.lower()
        if not any(kw in block_lower for kw in lkw_lower):
            continue

        # ── Right of label on same line ──────────────────────────────────
        candidates_right = [
            b for b in blocks
            if b is not block
            and abs(b.center_y - block.center_y) < max_y_gap
            and b.x > block.x2 - 10                    # must start after label
            and (b.x - block.x) < max_x_gap
            and len(b.text.strip()) > 1
            and not b.text.strip().endswith(":")
        ]
        if candidates_right:
            # Take leftmost (closest to label)
            best = min(candidates_right, key=lambda b: b.x)
            return best.text.strip(), [best], LS_LABEL_RIGHT

        # ── Below the label ──────────────────────────────────────────────
        candidates_below = [
            b for b in blocks
            if b is not block
            and b.y > block.y2 - 5
            and (b.y - block.y) < max_y_gap * 2.5
            and abs(b.x - block.x) < 220
            and len(b.text.strip()) > 1
            and not b.text.strip().endswith(":")
        ]
        if candidates_below:
            best = min(candidates_below, key=lambda b: b.y)
            return best.text.strip(), [best], LS_LABEL_BELOW

    return None, [], 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Field cleaners
# ─────────────────────────────────────────────────────────────────────────────

def _clean_name(raw: str | None) -> str | None:
    """
    Strip non-alphabetic noise, normalise whitespace, title-case.
    Returns None if the cleaned result is too short to be a real name.
    """
    if not raw:
        return None
    cleaned = re.sub(r"[^a-zA-Z\s\-\.]", "", raw).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.title() if len(cleaned) >= 3 else None


def _clean_date(raw: str | None) -> str | None:
    """
    Normalise any recognisable date format to DD/MM/YYYY.
    Returns the original stripped string if no pattern matches,
    so the caller still gets something to evaluate.
    """
    if not raw:
        return None
    patterns = [
        # DD/MM/YYYY  or  DD-MM-YYYY  or  DD.MM.YYYY
        (r"(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{4})", False),
        # YYYY/MM/DD  or  YYYY-MM-DD
        (r"(\d{4})[\/\-\.](\d{1,2})[\/\-\.](\d{1,2})", True),
    ]
    for pat, year_first in patterns:
        m = re.search(pat, raw)
        if m:
            g = m.groups()
            if year_first:
                y, mo, d = g
            else:
                d, mo, y = g
            return f"{d.zfill(2)}/{mo.zfill(2)}/{y}"
    return raw.strip() or None


def _clean_number(raw: str | None, pattern: str | None = None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if pattern:
        m = re.search(pattern, s)
        return m.group(0) if m else None
    return s or None


# ─────────────────────────────────────────────────────────────────────────────
# Text utilities
# ─────────────────────────────────────────────────────────────────────────────

def _join_text(blocks: list[OCRBlock]) -> str:
    return " ".join(b.text for b in blocks)


def _blocks_for_text(blocks: list[OCRBlock], text: str) -> list[OCRBlock]:
    """Return blocks whose text contains `text` (case-insensitive)."""
    t = text.lower()
    return [b for b in blocks if t in b.text.lower()]


# ─────────────────────────────────────────────────────────────────────────────
# Citizenship parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_citizenship(blocks: list[OCRBlock]) -> ParseResult:
    """
    Fields that physically exist on the Nepali citizenship certificate:
      Front (Devanagari): document_number, full_name (Nepali), birth_place, address
      Back  (English):    document_number, full_name, dob, gender,
                          birth_place, permanent_address

    We only model what we can reliably extract.
    """
    raw = _join_text(blocks)
    fc_map: dict[str, FieldConfidence] = {}
    fields: dict[str, str | None] = {
        "document_number":   None,
        "full_name":         None,
        "dob":               None,
        "gender":            None,
        "birth_place":       None,
        "permanent_address": None,
    }

    # ── document_number ──────────────────────────────────────────────────────
    # Format on back: "052028 – 33919" or "05-2028-33919" etc.
    cn_m = re.search(
        r"(?:Certificate\s*(?:No\.?|Number)|Citizenship\s*(?:No\.?|Certificate\s*No\.?))"
        r"[:\s]*([0-9]{2}[\/\-\s]*[0-9]{2,4}[\/\-\s]*[0-9]{3,6})",
        raw, re.IGNORECASE,
    )
    if cn_m:
        val = re.sub(r"\s+", "", cn_m.group(1)).strip(" -")
        src = _blocks_for_text(blocks, cn_m.group(1)[:6])
        fields["document_number"] = val
        fc_map["document_number"] = _fc("document_number", val, src, LS_REGEX_DIRECT)
    else:
        # Fallback: bare pattern in raw text
        bare = re.search(r"\b(\d{2}[-\/]\d{4}[-\/]\d{3,6})\b", raw)
        if bare:
            val = bare.group(1)
            src = _blocks_for_text(blocks, val[:5])
            fields["document_number"] = val
            fc_map["document_number"] = _fc("document_number", val, src, LS_REGEX_DIRECT * 0.9)

    # ── full_name ────────────────────────────────────────────────────────────
    # English back: "Full Name (in block): BIPLOV SHRESTHA"
    name_m = re.search(
        r"Full\s*Name\s*(?:\(in\s*block\))?[:\s]*([A-Z][A-Z\s]{2,40}?)(?=\s{2,}|Sex|Date|$)",
        raw, re.IGNORECASE,
    )
    if name_m:
        val = _clean_name(name_m.group(1))
        if val:
            src = _blocks_for_text(blocks, name_m.group(1).split()[0])
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, LS_REGEX_DIRECT)

    if not fields["full_name"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Full Name", "Name", "नाम", "नामथर"]
        )
        val = _clean_name(val_raw)
        if val:
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, ls)

    # ── dob ─────────────────────────────────────────────────────────────────
    # Back English: "Date Of Birth (AD): Year 1996 Month 09 Day 20"
    dob_long = re.search(
        r"Year\s*(\d{4})\s*Month\s*(\d{1,2})\s*Day\s*(\d{1,2})",
        raw, re.IGNORECASE,
    )
    if dob_long:
        y, mo, d = dob_long.groups()
        val = f"{d.zfill(2)}/{mo.zfill(2)}/{y}"
        src = _blocks_for_text(blocks, y)
        fields["dob"] = val
        fc_map["dob"] = _fc("dob", val, src, LS_REGEX_DIRECT)

    if not fields["dob"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Date of Birth", "DOB", "जन्ममिति", "Birth"]
        )
        val = _clean_date(val_raw)
        if val:
            fields["dob"] = val
            fc_map["dob"] = _fc("dob", val, src, ls)

    # ── gender ───────────────────────────────────────────────────────────────
    sex_m = re.search(r"Sex\s*[:\.]?\s*(M\b|F\b|Male|Female)", raw, re.IGNORECASE)
    if sex_m:
        raw_sex = sex_m.group(1).upper()
        val     = "Male" if raw_sex.startswith("M") else "Female"
        src     = _blocks_for_text(blocks, sex_m.group(1))
        fields["gender"] = val
        fc_map["gender"] = _fc("gender", val, src, LS_REGEX_DIRECT)

    # ── birth_place ──────────────────────────────────────────────────────────
    bp_m = re.search(
        r"Birth\s*Place\s*(?:\(in\s*block\))?[:\s]*([A-Za-z\u0900-\u097F\s]{2,30}?)(?=\s{2,}|Permanent|$)",
        raw, re.IGNORECASE,
    )
    if bp_m:
        val = bp_m.group(1).strip()
        src = _blocks_for_text(blocks, val[:4])
        fields["birth_place"] = val
        fc_map["birth_place"] = _fc("birth_place", val, src, LS_REGEX_DIRECT)

    if not fields["birth_place"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Birth Place", "जन्मस्थान", "जन्मस्थल"]
        )
        if val_raw:
            fields["birth_place"] = val_raw.strip()
            fc_map["birth_place"] = _fc("birth_place", val_raw, src, ls)

    # ── permanent_address ────────────────────────────────────────────────────
    # "Permanent Address (in block): District MORANG VDC/Municipality … Ward No. 01"
    addr_m = re.search(
        r"Permanent\s*Address\s*(?:\(in\s*block\))?[:\s]*(.+?)(?=Ward\s*No|$)",
        raw, re.IGNORECASE | re.DOTALL,
    )
    if addr_m:
        val = re.sub(r"\s{2,}", " ", addr_m.group(1)).strip()
        src = _blocks_for_text(blocks, val.split()[0] if val else "Address")
        fields["permanent_address"] = val
        fc_map["permanent_address"] = _fc("permanent_address", val, src, LS_REGEX_DIRECT)

    if not fields["permanent_address"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Permanent Address", "Address", "ठेगाना", "बासस्थान"]
        )
        if val_raw:
            fields["permanent_address"] = val_raw.strip()
            fc_map["permanent_address"] = _fc("permanent_address", val_raw, src, ls)

    return ParseResult("citizenship", fields, fc_map, raw)


# ─────────────────────────────────────────────────────────────────────────────
# PAN Card parser
# ────────────────────────────────────────────────────────────────────────────

def parse_pan(blocks: list[OCRBlock]) -> ParseResult:
    """
    Fields physically on the Nepali PAN card:
        document_number (9-digit), full_name, father_name, address, dob
    ID No. field also present — extracted opportunistically as id_no.
    """
    raw = _join_text(blocks)
    fc_map: dict[str, FieldConfidence] = {}
    fields: dict[str, str | None] = {
        "document_number": None,
        "full_name":       None,
        "father_name":     None,
        "address":         None,
        "dob":             None,
        # opportunistic
        "id_no":           None,
    }

    # ── document_number (PAN) — exactly 9 digits ─────────────────────────────
    pan_m = re.search(r"PAN\s*[:\.]?\s*(\d{9})", raw, re.IGNORECASE)
    if pan_m:
        val = pan_m.group(1)
        src = _blocks_for_text(blocks, val)
        fields["document_number"] = val
        fc_map["document_number"] = _fc("document_number", val, src, LS_REGEX_DIRECT)
    else:
        # Fallback: standalone 9-digit number
        bare = re.search(r"\b(\d{9})\b", raw)
        if bare:
            val = bare.group(1)
            src = _blocks_for_text(blocks, val)
            fields["document_number"] = val
            fc_map["document_number"] = _fc("document_number", val, src, LS_REGEX_DIRECT * 0.88)

    # ── full_name ────────────────────────────────────────────────────────────
    name_m = re.search(r"Name\s*[:\.]?\s*([A-Za-z\s]{3,50}?)(?=\s{2,}|Father|Address|$)",
                       raw, re.IGNORECASE)
    if name_m:
        val = _clean_name(name_m.group(1))
        if val:
            src = _blocks_for_text(blocks, name_m.group(1).split()[0])
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, LS_REGEX_DIRECT)

    if not fields["full_name"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["Name", "नाम"])
        val = _clean_name(val_raw)
        if val:
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, ls)

    # ── father_name ──────────────────────────────────────────────────────────
    fn_m = re.search(
        r"Father(?:\'?s)?\s*Name\s*[:\.]?\s*([A-Za-z\s]{3,50}?)(?=\s{2,}|Address|Date|ID|$)",
        raw, re.IGNORECASE,
    )
    if fn_m:
        val = _clean_name(fn_m.group(1))
        if val:
            src = _blocks_for_text(blocks, fn_m.group(1).split()[0])
            fields["father_name"] = val
            fc_map["father_name"] = _fc("father_name", val, src, LS_REGEX_DIRECT)

    if not fields["father_name"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Father's Name", "Father Name", "बाबुको"]
        )
        val = _clean_name(val_raw)
        if val:
            fields["father_name"] = val
            fc_map["father_name"] = _fc("father_name", val, src, ls)

    # ── address ──────────────────────────────────────────────────────────────
    addr_m = re.search(
        r"Address\s*[:\.]?\s*([A-Za-z0-9\-,\s]{3,60}?)(?=\s{2,}|Father|Date|ID|$)",
        raw, re.IGNORECASE,
    )
    if addr_m:
        val = addr_m.group(1).strip()
        src = _blocks_for_text(blocks, val[:6])
        fields["address"] = val
        fc_map["address"] = _fc("address", val, src, LS_REGEX_DIRECT)

    if not fields["address"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["Address", "ठेगाना"])
        if val_raw:
            fields["address"] = val_raw.strip()
            fc_map["address"] = _fc("address", val_raw, src, ls)

    # ── dob ──────────────────────────────────────────────────────────────────
    # Seen on PAN: "1971/07/23"
    dob_m = re.search(
        r"(?:Date\s*of\s*Birth|DOB|Birth)\s*[:\.]?\s*(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}|\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
        raw, re.IGNORECASE,
    )
    if dob_m:
        val = _clean_date(dob_m.group(1))
        src = _blocks_for_text(blocks, dob_m.group(1)[:4])
        fields["dob"] = val
        fc_map["dob"] = _fc("dob", val, src, LS_REGEX_DIRECT)

    if not fields["dob"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["Date of Birth", "DOB", "Birth"]
        )
        val = _clean_date(val_raw)
        if val:
            fields["dob"] = val
            fc_map["dob"] = _fc("dob", val, src, ls)

    # ── id_no (opportunistic) ─────────────────────────────────────────────────
    id_m = re.search(r"ID\s*No\.?\s*[:\.]?\s*(\S+)", raw, re.IGNORECASE)
    if id_m:
        val = id_m.group(1).strip()
        src = _blocks_for_text(blocks, val)
        fields["id_no"] = val
        fc_map["id_no"] = _fc("id_no", val, src, LS_REGEX_DIRECT)

    return ParseResult("pan", fields, fc_map, raw)


# ─────────────────────────────────────────────────────────────────────────────
# Driving License parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_license(blocks: list[OCRBlock]) -> ParseResult:
    """
    Fields physically on the Nepali driving license (front):
        document_number (DL No — may be blank on some cards)
        blood_group, full_name, address, license_office,
        dob, father_name, citizenship_no,
        issue_date, expiry_date, category
    Opportunistic: passport_no, contact_no
    NOT modelled: photo, signature, issuing-officer name
    """
    raw = _join_text(blocks)
    fc_map: dict[str, FieldConfidence] = {}
    fields: dict[str, str | None] = {
        "document_number": None,
        "blood_group":     None,
        "full_name":       None,
        "address":         None,
        "license_office":  None,
        "dob":             None,
        "father_name":     None,
        "citizenship_no":  None,
        "issue_date":      None,
        "expiry_date":     None,
        "category":        None,
        # opportunistic
        "passport_no":     None,
        "contact_no":      None,
    }

    # ── document_number (DL No) ───────────────────────────────────────────────
    dl_m = re.search(
        r"D\.?L\.?\s*No\.?\s*[:\.]?\s*([0-9][0-9\-]{4,})",
        raw, re.IGNORECASE,
    )
    if dl_m:
        val = dl_m.group(1).strip().rstrip("-")
        src = _blocks_for_text(blocks, val[:4])
        fields["document_number"] = val
        fc_map["document_number"] = _fc("document_number", val, src, LS_REGEX_DIRECT)

    # ── blood_group ───────────────────────────────────────────────────────────
    # Pattern: B+ or AB- etc.  "B.G.:" label is reliable.
    bg_m = re.search(r"B\.?G\.?\s*[:\.]?\s*((?:A|B|AB|O)[+\-])", raw, re.IGNORECASE)
    if bg_m:
        val = bg_m.group(1).upper()
        src = _blocks_for_text(blocks, val)
        fields["blood_group"] = val
        fc_map["blood_group"] = _fc("blood_group", val, src, LS_REGEX_DIRECT)
    else:
        bare_bg = re.search(r"\b(A|B|AB|O)[+\-]\b", raw)
        if bare_bg:
            val = bare_bg.group(0)
            src = _blocks_for_text(blocks, val)
            fields["blood_group"] = val
            fc_map["blood_group"] = _fc("blood_group", val, src, LS_REGEX_DIRECT * 0.85)

    # ── full_name ─────────────────────────────────────────────────────────────
    name_m = re.search(
        r"Name\s*[:\.]?\s*([A-Za-z\s]{3,50}?)(?=\s{2,}|Address|D\.O|F\/H|$)",
        raw, re.IGNORECASE,
    )
    if name_m:
        val = _clean_name(name_m.group(1))
        if val:
            src = _blocks_for_text(blocks, name_m.group(1).split()[0])
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, LS_REGEX_DIRECT)

    if not fields["full_name"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["Name"])
        val = _clean_name(val_raw)
        if val:
            fields["full_name"] = val
            fc_map["full_name"] = _fc("full_name", val, src, ls)

    # ── address ───────────────────────────────────────────────────────────────
    # On DL: multi-line "Address:\n Sindhupalchok, Bagmati,\n Nepal"
    addr_m = re.search(
        r"Address\s*[:\.]?\s*((?:[A-Za-z,\s]+\n?)+?)(?=License\s*Office|D\.O\.B|F\/H|$)",
        raw, re.IGNORECASE,
    )
    if addr_m:
        val = re.sub(r"\s{2,}", ", ", addr_m.group(1)).strip().strip(",")
        src = _blocks_for_text(blocks, val.split(",")[0][:6])
        fields["address"] = val
        fc_map["address"] = _fc("address", val, src, LS_REGEX_DIRECT)

    if not fields["address"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["Address"])
        if val_raw:
            fields["address"] = val_raw.strip()
            fc_map["address"] = _fc("address", val_raw, src, ls)

    # ── license_office ────────────────────────────────────────────────────────
    lo_m = re.search(r"License\s*Office\s*[:\.]?\s*([A-Za-z\s]{2,30}?)(?=\s{2,}|D\.O|$)",
                     raw, re.IGNORECASE)
    if lo_m:
        val = lo_m.group(1).strip()
        src = _blocks_for_text(blocks, val[:5])
        fields["license_office"] = val
        fc_map["license_office"] = _fc("license_office", val, src, LS_REGEX_DIRECT)

    if not fields["license_office"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["License Office"])
        if val_raw:
            fields["license_office"] = val_raw.strip()
            fc_map["license_office"] = _fc("license_office", val_raw, src, ls)

    # ── dob ───────────────────────────────────────────────────────────────────
    dob_m = re.search(
        r"D\.?O\.?B\.?\s*[:\.]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4}|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})",
        raw, re.IGNORECASE,
    )
    if dob_m:
        val = _clean_date(dob_m.group(1))
        src = _blocks_for_text(blocks, dob_m.group(1)[:4])
        fields["dob"] = val
        fc_map["dob"] = _fc("dob", val, src, LS_REGEX_DIRECT)

    if not fields["dob"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["D.O.B", "DOB", "Date of Birth"])
        val = _clean_date(val_raw)
        if val:
            fields["dob"] = val
            fc_map["dob"] = _fc("dob", val, src, ls)

    # ── father_name ───────────────────────────────────────────────────────────
    fh_m = re.search(
        r"F\/H\s*Name\s*[:\.]?\s*([A-Za-z\s]{3,50}?)(?=\s{2,}|Citizenship|D\.O|$)",
        raw, re.IGNORECASE,
    )
    if fh_m:
        val = _clean_name(fh_m.group(1))
        if val:
            src = _blocks_for_text(blocks, fh_m.group(1).split()[0])
            fields["father_name"] = val
            fc_map["father_name"] = _fc("father_name", val, src, LS_REGEX_DIRECT)

    if not fields["father_name"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["F/H Name", "Father"])
        val = _clean_name(val_raw)
        if val:
            fields["father_name"] = val
            fc_map["father_name"] = _fc("father_name", val, src, ls)

    # ── citizenship_no ────────────────────────────────────────────────────────
    cn_m = re.search(
        r"Citizenship\s*No\.?\s*[:\.]?\s*([0-9\/\-]{5,20})",
        raw, re.IGNORECASE,
    )
    if cn_m:
        val = cn_m.group(1).strip()
        src = _blocks_for_text(blocks, val[:4])
        fields["citizenship_no"] = val
        fc_map["citizenship_no"] = _fc("citizenship_no", val, src, LS_REGEX_DIRECT)

    if not fields["citizenship_no"]:
        val_raw, src, ls = _find_value_after_label(blocks, ["Citizenship No"])
        if val_raw:
            fields["citizenship_no"] = val_raw.strip()
            fc_map["citizenship_no"] = _fc("citizenship_no", val_raw, src, ls)

    # ── issue_date ────────────────────────────────────────────────────────────
    doi_m = re.search(
        r"D\.?O\.?I\.?\s*[:\.]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
        raw, re.IGNORECASE,
    )
    if doi_m:
        val = _clean_date(doi_m.group(1))
        src = _blocks_for_text(blocks, doi_m.group(1)[:4])
        fields["issue_date"] = val
        fc_map["issue_date"] = _fc("issue_date", val, src, LS_REGEX_DIRECT)

    if not fields["issue_date"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["D.O.I", "Issue Date", "DOI"]
        )
        val = _clean_date(val_raw)
        if val:
            fields["issue_date"] = val
            fc_map["issue_date"] = _fc("issue_date", val, src, ls)

    # ── expiry_date ───────────────────────────────────────────────────────────
    doe_m = re.search(
        r"D\.?O\.?E\.?\s*[:\.]?\s*(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{4})",
        raw, re.IGNORECASE,
    )
    if doe_m:
        val = _clean_date(doe_m.group(1))
        src = _blocks_for_text(blocks, doe_m.group(1)[:4])
        fields["expiry_date"] = val
        fc_map["expiry_date"] = _fc("expiry_date", val, src, LS_REGEX_DIRECT)

    if not fields["expiry_date"]:
        val_raw, src, ls = _find_value_after_label(
            blocks, ["D.O.E", "Expiry", "DOE"]
        )
        val = _clean_date(val_raw)
        if val:
            fields["expiry_date"] = val
            fc_map["expiry_date"] = _fc("expiry_date", val, src, ls)

    # ── category ──────────────────────────────────────────────────────────────
    cat_m = re.search(r"Category\s*[:\.]?\s*([A-D][,A-D\s]*)", raw, re.IGNORECASE)
    if cat_m:
        val = cat_m.group(1).strip().rstrip(",")
        src = _blocks_for_text(blocks, "Category")
        fields["category"] = val
        fc_map["category"] = _fc("category", val, src, LS_REGEX_DIRECT)

    # ── passport_no (opportunistic) ───────────────────────────────────────────
    pp_m = re.search(r"Passport\s*No\.?\s*[:\.]?\s*(\S+)", raw, re.IGNORECASE)
    if pp_m:
        val = pp_m.group(1).strip()
        # "0" means blank — discard
        if val and val != "0":
            src = _blocks_for_text(blocks, val)
            fields["passport_no"] = val
            fc_map["passport_no"] = _fc("passport_no", val, src, LS_REGEX_DIRECT)

    # ── contact_no (opportunistic) ────────────────────────────────────────────
    ct_m = re.search(r"Contact\s*No\.?\s*[:\.]?\s*(\d[\d\s\-]{6,})", raw, re.IGNORECASE)
    if ct_m:
        val = ct_m.group(1).strip()
        src = _blocks_for_text(blocks, val[:4])
        fields["contact_no"] = val
        fc_map["contact_no"] = _fc("contact_no", val, src, LS_REGEX_DIRECT)

    return ParseResult("license", fields, fc_map, raw)


# ─────────────────────────────────────────────────────────────────────────────
# Document type detector
# ─────────────────────────────────────────────────────────────────────────────

def detect_document_type(blocks: list[OCRBlock]) -> str:
    """
    Score keyword signals per document type.
    Returns the winner only if its score strictly exceeds 0.

    Tie: return 'unknown' — safer than guessing.
    """
    raw = _join_text(blocks).lower()

    signals: dict[str, list[str]] = {
        "citizenship": [
            "citizenship", "नागरिकता", "नागरिकताको",
            "citizenship certificate", "गृह मन्त्रालय",
            "certificate no", "full name (in block)",
        ],
        "pan": [
            "permanent account", "inland revenue",
            "pan", "pan card", "pan.",
            "permanent account number",
        ],
        "license": [
            "driving license", "transport management",
            "d.l.no", "dl no", "license office",
            "सवारी चालक अनुमतिपत्र",
            "d.o.i", "d.o.e",
        ],
    }

    scores: dict[str, int] = {k: 0 for k in signals}
    for doc_type, keywords in signals.items():
        for kw in keywords:
            if kw in raw:
                scores[doc_type] += 1

    best_type  = max(scores, key=scores.get)
    best_score = scores[best_type]

    if best_score == 0:
        return "unknown"

    # Check for tie
    top = [k for k, v in scores.items() if v == best_score]
    return best_type if len(top) == 1 else "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_document(blocks: list[OCRBlock]) -> ParseResult:
    """
    Auto-detect document type and dispatch to the correct parser.
    Called by the service layer after OCRExtractor validates the image.
    """
    doc_type = detect_document_type(blocks)
    logger.info("Detected document type: %s", doc_type)

    parsers = {
        "citizenship": parse_citizenship,
        "pan":         parse_pan,
        "license":     parse_license,
    }

    parser = parsers.get(doc_type)
    if not parser:
        logger.warning("Unknown document type — returning empty result.")
        return ParseResult(
            document_type="unknown",
            fields={},
            field_confidences={},
            raw_text=_join_text(blocks),
        )

    return parser(blocks)



