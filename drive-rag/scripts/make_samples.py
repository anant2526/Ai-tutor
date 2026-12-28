"""Writes the fictional company documents in sample_docs/. Run: python -m scripts.make_samples"""
import docx
import pymupdf

from core.config import ROOT

FOLDER = ROOT / "sample_docs"

COMPLIANCE = [
    ("Compliance Policy", None),
    ("1. Purpose", "This policy explains how employees of Northwind Traders (a fictional company) follow laws and "
     "internal rules. It applies to all employees, interns and contractors."),
    ("2. Training", "Every employee completes compliance training within 30 days of joining and repeats it every "
     "year in April. Managers receive a list of open trainings on the first Monday of each month."),
    ("3. Gifts", "Employees may accept gifts worth up to 2,000 rupees. Larger gifts must be refused or handed to the "
     "compliance officer. Cash is never allowed, whatever the amount."),
    ("4. Data protection", "Customer data may only be stored in approved systems. Personal data is deleted 24 months "
     "after the last order unless the law requires a longer period. A suspected data breach must be reported to "
     "security@northwind.example within 4 hours."),
    ("5. Reporting concerns", "Concerns can be reported to the compliance officer or anonymously through the hotline. "
     "Nobody may be punished for a report made in good faith."),
]


def main():
    FOLDER.mkdir(exist_ok=True)
    pdf = pymupdf.open()
    for number, sections in enumerate((COMPLIANCE[:3], COMPLIANCE[3:5], COMPLIANCE[5:]), start=1):
        page = pdf.new_page()
        page.insert_text((72, 40), "Northwind Traders - Internal", fontsize=8)
        page.insert_text((72, 810), f"Page {number} of 3", fontsize=8)
        y = 90
        for title, body in sections:
            page.insert_text((72, y), title, fontsize=20 if body is None else 14, fontname="hebo")
            y += 14
            if body:
                page.insert_textbox((72, y, 520, y + 120), body, fontsize=11)
                y += 120
            else:
                y += 26
    pdf.save(FOLDER / "compliance_policy.pdf")

    d = docx.Document()
    d.add_heading("Refund Policy", 0)
    d.add_heading("Who can get a refund", 1)
    d.add_paragraph("Customers can return a product within 30 days of delivery for a full refund. The product must be "
                    "unused and in its original packaging. Sale items can only be exchanged.")
    d.add_heading("How refunds are paid", 1)
    d.add_paragraph("Refunds go back to the original payment method within 7 working days after the return arrives at "
                    "our warehouse. Shipping costs are only refunded when the product was damaged or wrong.")
    d.add_heading("Approval limits", 1)
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Refund amount", "Who approves"
    for amount, who in (("Up to 5,000 rupees", "Support agent"), ("5,001 to 50,000 rupees", "Team lead"),
                        ("More than 50,000 rupees", "Head of finance")):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = amount, who
    d.save(FOLDER / "refund_policy.docx")

    (FOLDER / "support_sop.txt").write_text("""SUPPORT TICKET PROCEDURE

1. Opening a ticket
Every customer message becomes a ticket within 15 minutes during office hours. Office hours are 9:00 to 18:00, Monday to Saturday.

2. Priorities
- P1: the customer cannot order or pay. First reply within 30 minutes.
- P2: a feature is broken but there is a workaround. First reply within 4 hours.
- P3: questions and wishes. First reply within 2 working days.

3. Escalation
A P1 ticket that is not solved after 2 hours goes to the engineer on call. After 4 hours the head of support informs the customer by phone.

4. Closing
A ticket is closed when the customer confirms the solution, or after 7 days without a reply.
""", encoding="utf-8")

    (FOLDER / "leave_policy.md").write_text("""# Leave Policy

## Annual leave
Employees have 24 days of paid leave per year. Up to 6 unused days can be moved to the next year and must be used by 31 March.

## Sick leave
Employees have 12 days of paid sick leave per year. A medical certificate is needed from the third day in a row.

## How to apply
Apply in the HR portal at least 14 days before the leave starts. The manager answers within 3 working days.
""", encoding="utf-8")


if __name__ == "__main__":
    main()
