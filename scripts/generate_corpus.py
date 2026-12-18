"""Generate the sample corpus: 12 fictional vendor contracts (PDF) plus the eval golden set.

All vendors and the customer are invented. Every contract uses the same clause
template and the same boilerplate, and only the commercial terms differ. That
mirrors real vendor paperwork and is exactly what makes naive RAG confuse vendors.

Run:  python scripts/generate_corpus.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
CUSTOMER = "Orbital Retail Ltd."

# None for convenience_notice_days means termination for convenience is not permitted.
VENDORS = [
    # name, term_m, renewal_notice_d, convenience_notice_d, cure_d, net_d, late_fee_pct,
    # liability_cap_m, uptime_pct, credit_cap_pct, retention_d, breach_h, law, price_cap_pct
    ("Bluefin Analytics", 12, 60, 90, 30, 30, 1.5, 12, 99.9, 10, 30, 72, "State of New York", 5),
    ("Cedarline Cloud", 36, 90, None, 30, 45, 1.0, 24, 99.95, 25, 60, 48, "State of Delaware", 3),
    ("Driftwood Data", 24, 30, 60, 15, 30, 2.0, 12, 99.5, 15, 90, 72, "State of California", 7),
    ("Emberforge Security", 12, 45, 30, 30, 15, 1.5, 6, 99.99, 30, 30, 24, "England and Wales", 4),
    ("Fernhill HR", 12, 30, 30, 20, 60, 1.0, 12, 99.5, 10, 180, 72, "State of Texas", 6),
    ("Granite Payments", 36, 120, 180, 45, 30, 1.25, 18, 99.95, 20, 365, 24, "State of New York", 3),
    ("Halcyon Mail", 12, 30, 30, 30, 30, 1.5, 12, 99.9, 10, 14, 72, "State of Washington", 8),
    ("Ironbark Logistics", 24, 60, 90, 30, 45, 1.0, 12, 99.8, 15, 45, 48, "State of Illinois", 5),
    ("Juniper Signal", 12, 60, None, 30, 30, 1.5, 12, 99.9, 10, 30, 36, "State of Delaware", 5),
    ("Kestrel CRM", 36, 90, 120, 30, 30, 1.5, 24, 99.9, 20, 90, 48, "State of Massachusetts", 4),
    ("Lumen Ledger", 24, 60, 60, 30, 30, 1.0, 12, 99.95, 25, 730, 24, "State of New York", 3),
    ("Mossgate Storage", 12, 30, 30, 10, 30, 2.0, 3, 99.0, 5, 7, 72, "State of Oregon", 10),
]
FIELDS = [
    "name", "term_months", "renewal_notice_days", "convenience_notice_days", "cure_days",
    "net_days", "late_fee_pct", "liability_cap_months", "uptime_pct", "credit_cap_pct",
    "retention_days", "breach_hours", "governing_law", "price_cap_pct",
]

WORDS = {
    3: "three", 6: "six", 7: "seven", 10: "ten", 12: "twelve", 14: "fourteen", 15: "fifteen",
    18: "eighteen", 20: "twenty", 24: "twenty-four", 30: "thirty", 36: "thirty-six",
    45: "forty-five", 48: "forty-eight", 60: "sixty", 72: "seventy-two", 90: "ninety",
    120: "one hundred twenty", 180: "one hundred eighty", 365: "three hundred sixty-five",
    730: "seven hundred thirty",
}


def w(n: int) -> str:
    """Legal style number: 'ninety (90)'."""
    return f"{WORDS[n]} ({n})"


def contract_sections(v: dict) -> list[tuple[str, list[str]]]:
    p = f"the {v['name']} platform"
    if v["convenience_notice_days"] is None:
        conv = ("5.1 Neither party may terminate this Agreement for convenience during the Initial "
                "Term or any Renewal Term. Customer's only rights to end this Agreement early are "
                "those set out in Section 5.2.")
    else:
        conv = (f"5.1 Customer may terminate this Agreement for convenience on "
                f"{w(v['convenience_notice_days'])} days' prior written notice to Provider. Fees "
                "paid in advance for the period after the effective date of termination are not refundable.")
    return [
        ("1. Definitions", [
            "1.1 \"Affiliate\" means any entity that directly or indirectly controls, is controlled by, "
            "or is under common control with a party, where control means ownership of more than fifty "
            "percent of the voting interests of the entity.",
            "1.2 \"Customer Data\" means all electronic data, files and information submitted by or for "
            "Customer to the Service, including personal data of Customer's employees and end customers.",
            f"1.3 \"Service\" means {p} and the related online services ordered by Customer under an "
            "Order Form, including any updates, enhancements and documentation Provider makes generally available.",
            "1.4 \"Order Form\" means an ordering document signed by both parties that specifies the "
            "Service, the subscription quantities, the Fees and the subscription period.",
            "1.5 \"Security Incident\" means any unauthorised access to, or acquisition, disclosure or "
            "loss of, Customer Data held by Provider or its subprocessors.",
            "1.6 \"Scheduled Maintenance\" means planned downtime announced at least forty-eight hours in "
            "advance and performed outside business hours in Customer's primary time zone.",
        ]),
        ("2. Subscription and Access", [
            "2.1 Subject to this Agreement, Provider grants Customer a non-exclusive, non-transferable "
            "right during the subscription term to access and use the Service for its internal business purposes.",
            "2.2 Customer is responsible for all activity under its user accounts, for the accuracy of "
            "Customer Data, and for keeping user credentials confidential.",
            "2.3 Customer shall not sell, resell, sublicense or frame the Service, reverse engineer it, or "
            "use it to build a competing product or to send unlawful content.",
        ]),
        ("3. Fees and Payment", [
            "3.1 Customer shall pay the fees set out in each Order Form (the \"Fees\"). Fees are quoted "
            "and payable in United States dollars and exclude taxes.",
            f"3.2 Provider will invoice Fees annually in advance. Customer shall pay each undisputed "
            f"invoice within {w(v['net_days'])} days of the invoice date.",
            f"3.3 Overdue amounts accrue late charges at {v['late_fee_pct']}% per month, or the highest "
            "rate permitted by law if lower, from the due date until paid.",
            f"3.4 Provider may increase the Fees upon renewal by no more than {v['price_cap_pct']}% over "
            "the Fees for the immediately preceding term, on at least sixty days' written notice.",
        ]),
        ("4. Term and Renewal", [
            f"4.1 This Agreement begins on the Effective Date and continues for an initial term of "
            f"{w(v['term_months'])} months (the \"Initial Term\").",
            f"4.2 Thereafter, this Agreement renews automatically for successive twelve (12) month periods "
            f"(each a \"Renewal Term\") unless either party gives written notice of non-renewal at least "
            f"{w(v['renewal_notice_days'])} days before the end of the then-current term.",
        ]),
        ("5. Termination", [
            conv,
            f"5.2 Either party may terminate this Agreement for cause if the other party materially "
            f"breaches it and fails to cure the breach within {w(v['cure_days'])} days after receiving "
            "written notice describing the breach in reasonable detail.",
            "5.3 Upon any termination, all rights granted to Customer end, and Customer shall pay all "
            "Fees accrued up to the effective date of termination.",
        ]),
        ("6. Service Levels", [
            f"6.1 Provider will make the Service available at least {v['uptime_pct']}% of the time in "
            "each calendar month, excluding Scheduled Maintenance and events described in Section 11.",
            f"6.2 If availability in a month falls below that commitment, Customer is entitled to service "
            f"credits as described in the service level schedule. Total service credits in any month shall "
            f"not exceed {v['credit_cap_pct']}% of the monthly Fees for the affected Service.",
            "6.3 Service credits are Customer's sole and exclusive remedy for any failure to meet the "
            "availability commitment, and must be requested within thirty days of the month concerned.",
        ]),
        ("7. Data Protection and Security", [
            "7.1 Provider shall maintain administrative, physical and technical safeguards designed to "
            "protect Customer Data, consistent with recognised industry standards.",
            "7.2 Provider shall process Customer Data only on Customer's documented instructions and "
            "shall ensure its personnel are bound by confidentiality obligations.",
            f"7.3 Provider shall notify Customer without undue delay, and in any event within "
            f"{w(v['breach_hours'])} hours, after becoming aware of a Security Incident.",
            f"7.4 Following termination or expiry, Provider shall retain Customer Data for "
            f"{w(v['retention_days'])} days, during which Customer may export it, after which Provider "
            "shall permanently delete it.",
        ]),
        ("8. Confidentiality", [
            "8.1 Each party shall protect the other party's Confidential Information with at least the "
            "degree of care it uses for its own similar information, and no less than reasonable care.",
            "8.2 Confidential Information excludes information that is or becomes public through no fault "
            "of the receiving party, or that the receiving party already knew or independently developed.",
            "8.3 A party may disclose Confidential Information if required by law, after giving the other "
            "party prompt notice where legally permitted.",
        ]),
        ("9. Limitation of Liability", [
            "9.1 Neither party shall be liable for any indirect, incidental, special, consequential or "
            "punitive damages, or for lost profits or revenues, however caused.",
            f"9.2 Each party's total aggregate liability arising out of this Agreement shall not exceed the "
            f"total Fees paid or payable by Customer in the {w(v['liability_cap_months'])} months "
            "preceding the event giving rise to the claim.",
            "9.3 The limits in this Section do not apply to Customer's payment obligations or to either "
            "party's indemnification obligations.",
        ]),
        ("10. Intellectual Property", [
            "10.1 Provider retains all right, title and interest in the Service. Customer retains all "
            "right, title and interest in Customer Data.",
            "10.2 Customer grants Provider a limited licence to host, copy and process Customer Data only "
            "as necessary to provide the Service.",
        ]),
        ("11. Force Majeure", [
            "11.1 Neither party is liable for delay or failure to perform caused by events beyond its "
            "reasonable control, including natural disasters, war, labour disputes and internet outages.",
        ]),
        ("12. Governing Law and Disputes", [
            f"12.1 This Agreement is governed by the laws of the {v['governing_law']}, without regard to "
            "its conflict-of-laws principles.",
            "12.2 The parties shall first attempt to resolve any dispute through good-faith negotiation "
            "between senior executives for a period of thirty days.",
        ]),
        ("13. General", [
            "13.1 Neither party may assign this Agreement without the other's consent, except to an "
            "Affiliate or a successor in a merger or acquisition.",
            "13.2 This Agreement, together with all Order Forms, is the entire agreement between the "
            "parties and supersedes all prior agreements about its subject matter.",
            "13.3 Notices must be in writing and are effective on receipt when delivered personally, by "
            "courier or by email with confirmation of receipt.",
        ]),
    ]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def write_pdf(v: dict, path: Path) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=14, spaceAfter=7)
    head = ParagraphStyle("head", parent=styles["Heading3"], spaceBefore=10, spaceAfter=6)
    story = [
        Paragraph("MASTER SUBSCRIPTION AGREEMENT", styles["Title"]),
        Paragraph(
            f"This Master Subscription Agreement (the \"Agreement\") is made between {v['name']}, Inc. "
            f"(\"Provider\") and {CUSTOMER} (\"Customer\"), effective as of the date of the last signature "
            "below (the \"Effective Date\").", body),
        Spacer(1, 0.15 * inch),
    ]
    for heading, clauses in contract_sections(v):
        story.append(Paragraph(heading, head))
        story.extend(Paragraph(c, body) for c in clauses)
    SimpleDocTemplate(str(path), pagesize=LETTER, topMargin=0.9 * inch, bottomMargin=0.9 * inch).build(story)


def golden_set(vendors: list[dict]) -> dict:
    no_conv = ["not permitted", "cannot", "may not", "not allowed", "no right", "does not", "doesn't", "not able"]
    lookup = []
    for v in vendors:
        n = v["name"]
        conv = v["convenience_notice_days"]
        law_core = v["governing_law"].replace("State of ", "")
        items = [
            (f"What notice period applies if we terminate the {n} agreement for convenience?",
             "5. Termination", no_conv if conv is None else [str(conv)]),
            (f"What uptime does {n} commit to?", "6. Service Levels", [str(v["uptime_pct"])]),
            (f"How long does {n} keep our data after the contract ends?",
             "7. Data Protection and Security", [str(v["retention_days"])]),
            (f"Within how many hours must {n} tell us about a security incident?",
             "7. Data Protection and Security", [str(v["breach_hours"])]),
            (f"What are the payment terms for {n} invoices?", "3. Fees and Payment", [str(v["net_days"])]),
            (f"Which law governs the {n} agreement?", "12. Governing Law and Disputes", [law_core]),
            (f"What is the liability cap in the {n} contract?", "9. Limitation of Liability",
             [str(v["liability_cap_months"])]),
            (f"How much notice do we need to give to stop the {n} contract from auto-renewing?",
             "4. Term and Renewal", [str(v["renewal_notice_days"])]),
        ]
        lookup += [{"question": q, "vendor": n, "section": s, "expected_any": e} for q, s, e in items]

    def names(pred):
        return sorted(v["name"] for v in vendors if pred(v))

    def extreme(key, fn, allowed=lambda v: True):
        vals = [v[key] for v in vendors if allowed(v)]
        target = fn(vals)
        return names(lambda v: allowed(v) and v[key] == target)

    has_conv = lambda v: v["convenience_notice_days"] is not None
    compare = [
        {"question": "Which vendor requires the longest notice to terminate for convenience?",
         "expected_vendors": extreme("convenience_notice_days", max, has_conv)},
        {"question": "Which vendors do not allow termination for convenience at all?",
         "expected_vendors": names(lambda v: not has_conv(v))},
        {"question": "Compare the uptime commitments across all vendors. Which is highest and which is lowest?",
         "expected_vendors": extreme("uptime_pct", max) + extreme("uptime_pct", min)},
        {"question": "Which vendor keeps our data the longest after termination?",
         "expected_vendors": extreme("retention_days", max)},
        {"question": "Which vendors must notify us of a security incident within 24 hours?",
         "expected_vendors": names(lambda v: v["breach_hours"] <= 24)},
        {"question": "Which contract has the lowest liability cap?",
         "expected_vendors": extreme("liability_cap_months", min)},
        {"question": "Which vendor gives us the longest time to pay invoices?",
         "expected_vendors": extreme("net_days", max)},
    ]
    unanswerable = [
        {"question": "What does the Bluefin Analytics contract say about carbon offsets?", "vendor": "Bluefin Analytics"},
        {"question": "What is the address of the Kestrel CRM office in Paris?", "vendor": "Kestrel CRM"},
        # A yes/no question: a grounded "no, the contract doesn't include it" is also correct.
        {"question": "Does the Halcyon Mail agreement include a non-compete for our employees?", "vendor": "Halcyon Mail",
         "also_accept": ["does not include", "doesn't include", "does not contain", "no non-compete"]},
        {"question": "What discount does Driftwood Data give for prepaying five years?", "vendor": "Driftwood Data"},
    ]
    return {"lookup": lookup, "compare": compare, "unanswerable": unanswerable}


def generate(out_dir: Path = ROOT / "data" / "contracts", eval_dir: Path = ROOT / "eval") -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    vendors = [dict(zip(FIELDS, row)) for row in VENDORS]
    for v in vendors:
        write_pdf(v, out_dir / f"{slug(v['name'])}_msa.pdf")
    (out_dir.parent / "ground_truth.json").write_text(json.dumps(vendors, indent=2))
    (eval_dir / "golden_set.json").write_text(json.dumps(golden_set(vendors), indent=2))
    return vendors


if __name__ == "__main__":
    vs = generate()
    print(f"Wrote {len(vs)} contracts to data/contracts and the golden set to eval/golden_set.json")
