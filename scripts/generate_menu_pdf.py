"""Generate the Saffron Table menu PDF (exactly 5 pages) and data/menu_facts.json.

Single source of truth: every fact lives in the Python structures below and is
written to BOTH the PDF (for RAG ingestion) and menu_facts.json (for building
the LoRA dataset and the evaluation set). That way the two never drift apart.

Layout rules (chosen so text extraction is clean for the RAG pipeline):
  * single column, Helvetica only, plain headings, no images or tables
  * ASCII-only text (no curly quotes, em dashes or ligatures)
  * each menu item is ONE paragraph block with labelled lines
    (Description:, Ingredients:, Tags: ...)
  * explicit page breaks, so each topic lands on a known page number

Deliberately NOT on the menu (used as refusal test questions): sushi, pizza,
alcohol. Don't mention them anywhere, not even as "we don't serve X". If the PDF
says it, the correct answer is a grounded "no", not a refusal.

Usage:  python scripts/generate_menu_pdf.py [--out-dir data]
The restaurant name comes from the RESTAURANT_NAME env var (default "Saffron Table").
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

RESTAURANT_NAME = os.getenv("RESTAURANT_NAME", "Saffron Table")
TOTAL_PAGES = 5

# --------------------------------------------------------------------------
# Page 1: About
# --------------------------------------------------------------------------
ABOUT = {
    "page": 1,
    "tagline": "Pakistani and Mughlai kitchen",
    "story": (
        f"{RESTAURANT_NAME} is a family-owned Pakistani and Mughlai restaurant founded in 2014 "
        "by Chef Nadia Rahman. Our dishes are cooked fresh every day using halal meat, "
        "hand-ground spices and saffron from Kashmir. All meat served at "
        f"{RESTAURANT_NAME} is 100 percent halal certified."
    ),
    "address": "42-B Main Boulevard, Gulberg III, Lahore 54660, Pakistan",
    "landmark": "Opposite Liberty Market roundabout, next to the Gulberg Post Office",
    "opening_hours": {
        "Monday to Thursday": "12:00 PM to 11:00 PM",
        "Friday": "2:00 PM to 11:30 PM (opens after Jumma prayers)",
        "Saturday and Sunday": "12:00 PM to 12:00 AM (midnight)",
    },
    "weekend_breakfast": "Saturday and Sunday from 9:00 AM to 11:30 AM",
    "kitchen_last_order": "30 minutes before closing time",
    "holiday_closure": "Closed on the first day of Eid ul Fitr and the first day of Eid ul Adha",
    "phone": "+92 42 3575 0101",
    "whatsapp": "+92 321 7000 101",
    "email": "hello@saffrontable.example",
    "website": "www.saffrontable.example",
    "seating_capacity": 80,
    "private_dining_room_capacity": 20,
    "reservations": [
        "Reservations can be made by phone, WhatsApp or on our website.",
        "Online and phone reservations are accepted for groups of up to 12 guests.",
        "Groups of more than 12 guests must book at least 48 hours in advance and pay a "
        "deposit of PKR 5,000, which is adjusted in the final bill.",
        "Reserved tables are held for 15 minutes after the booking time.",
        "The private dining room seats up to 20 guests and must be booked at least 3 days "
        "in advance with a minimum spend of PKR 40,000.",
        "Walk-in guests are welcome, subject to availability.",
    ],
    "facilities": (
        "Free valet parking, wheelchair access, free Wi-Fi, high chairs for children, "
        "and a separate family hall. Dress code is smart casual."
    ),
}

# --------------------------------------------------------------------------
# Menu items. dietary: "Vegan" | "Vegetarian" | "Non-vegetarian"
# allergens use a fixed vocabulary: gluten, dairy, nuts, egg, fish, soy, mustard, sesame
# --------------------------------------------------------------------------
STARTERS = [
    dict(name="Vegetable Samosa", price=650, serving="2 pieces", dietary="Vegan",
         description="Crisp pastry triangles filled with spiced potato and green peas, served with mint chutney.",
         ingredients=["wheat flour pastry", "potato", "green peas", "cumin", "coriander", "green chilli", "sunflower oil"],
         allergens=["gluten"]),
    dict(name="Chicken Seekh Kebab Bites", price=1250, serving="6 pieces", dietary="Non-vegetarian",
         description="Minced chicken kebabs grilled on skewers over charcoal.",
         ingredients=["minced chicken", "onion", "ginger", "garlic", "green chilli", "coriander", "egg", "gram flour"],
         allergens=["egg"]),
    dict(name="Paneer Tikka", price=1350, serving="6 pieces", dietary="Vegetarian",
         description="Cubes of cottage cheese marinated in spiced yogurt and roasted in the tandoor.",
         ingredients=["paneer", "yogurt", "bell pepper", "onion", "Kashmiri chilli", "mustard oil"],
         allergens=["dairy", "mustard"]),
    dict(name="Aloo Chaat", price=750, serving="1 bowl", dietary="Vegan",
         description="Tangy street-style salad of potatoes and chickpeas with tamarind chutney.",
         ingredients=["potato", "chickpeas", "tamarind chutney", "onion", "tomato", "chaat masala", "mint"],
         allergens=[]),
    dict(name="Dahi Bhalla", price=800, serving="4 pieces", dietary="Vegetarian",
         description="Soft lentil dumplings soaked in chilled yogurt and topped with sweet chutney.",
         ingredients=["urad lentil dumplings", "yogurt", "tamarind chutney", "roasted cumin", "red chilli"],
         allergens=["dairy"]),
    dict(name="Fish Pakora", price=1450, serving="8 pieces", dietary="Non-vegetarian",
         description="Boneless fish fried in a spiced gram flour batter, served with lemon.",
         ingredients=["boneless sole fillet", "gram flour", "carom seeds", "egg", "lemon", "red chilli"],
         allergens=["fish", "egg"]),
    dict(name="Chicken Corn Soup", price=850, serving="1 bowl (350 ml)", dietary="Non-vegetarian",
         description="Thick, comforting soup of shredded chicken and sweet corn.",
         ingredients=["chicken stock", "shredded chicken", "sweet corn", "egg", "cornflour", "soy sauce"],
         allergens=["egg", "soy", "gluten"]),
    dict(name="Lentil Shorba", price=750, serving="1 bowl (350 ml)", dietary="Vegan",
         description="Smooth red lentil soup with garlic, cumin and a squeeze of lemon.",
         ingredients=["red lentils", "tomato", "garlic", "cumin", "lemon", "coriander"],
         allergens=[]),
    dict(name="Mutton Yakhni Shorba", price=950, serving="1 bowl (350 ml)", dietary="Non-vegetarian",
         description="Slow-simmered mutton bone broth with whole spices.",
         ingredients=["mutton bone broth", "ginger", "black pepper", "fennel", "cinnamon", "coriander"],
         allergens=[]),
]

MAINS = [
    dict(name="Chicken Karahi", price=2450, price_variants={"Half kg (serves 2)": 2450, "Full kg (serves 4)": 4650},
         portion="Half kg serves 2, full kg serves 4", spice="Medium-Hot", dietary="Non-vegetarian",
         description="Wok-cooked chicken in tomato, ginger and green chilli, finished with butter, cream and cashews.",
         ingredients=["chicken", "tomato", "ginger", "green chilli", "butter", "cream", "cashew nuts"],
         allergens=["dairy", "nuts"]),
    dict(name="Mutton Karahi", price=3450, price_variants={"Half kg (serves 2)": 3450, "Full kg (serves 4)": 6650},
         portion="Half kg serves 2, full kg serves 4", spice="Medium", dietary="Non-vegetarian",
         description="Tender mutton cooked in its own juices with tomato, black pepper and ghee.",
         ingredients=["mutton", "tomato", "ginger", "garlic", "green chilli", "black pepper", "ghee"],
         allergens=["dairy"]),
    dict(name="Butter Chicken", price=1950, portion="400 g, serves 1", spice="Mild", dietary="Non-vegetarian",
         description="Charcoal-grilled chicken tikka in a creamy tomato and butter sauce.",
         ingredients=["chicken tikka", "tomato", "butter", "cream", "dried fenugreek", "cashew paste"],
         allergens=["dairy", "nuts"]),
    dict(name="Chicken Biryani", price=1650, portion="500 g, serves 1", spice="Medium", dietary="Non-vegetarian",
         description="Layered basmati rice and spiced chicken cooked on dum, served with raita.",
         ingredients=["basmati rice", "chicken", "yogurt", "fried onion", "saffron", "mint", "potato"],
         allergens=["dairy"]),
    dict(name="Beef Nihari", price=2150, portion="450 g, serves 1", spice="Medium", dietary="Non-vegetarian",
         description="Beef shank slow-cooked overnight for 8 hours, garnished with ginger and green chilli.",
         ingredients=["beef shank", "bone marrow", "wheat flour", "ghee", "ginger", "nihari spice mix"],
         allergens=["gluten", "dairy"]),
    dict(name="Saffron Lamb Shank", price=3950, portion="1 shank (about 600 g), serves 1", spice="Mild",
         dietary="Non-vegetarian", signature=True,
         description="Our signature dish: lamb shank braised for 4 hours in saffron and almond gravy.",
         ingredients=["lamb shank", "saffron", "yogurt", "almonds", "cardamom", "onion"],
         allergens=["dairy", "nuts"]),
    dict(name="Fish Tikka Masala", price=2850, portion="400 g, serves 1", spice="Medium-Hot", dietary="Non-vegetarian",
         description="Tandoor-grilled fish in a spiced tomato and mustard masala.",
         ingredients=["boneless sole fillet", "yogurt", "tomato", "mustard seeds", "lemon", "red chilli"],
         allergens=["fish", "dairy", "mustard"]),
    dict(name="Palak Paneer", price=1550, portion="350 g, serves 1", spice="Mild", dietary="Vegetarian",
         description="Cottage cheese cubes in a smooth spinach and garlic gravy.",
         ingredients=["spinach", "paneer", "cream", "garlic", "green chilli"],
         allergens=["dairy"]),
    dict(name="Daal Makhani", price=1250, portion="350 g, serves 1", spice="Mild", dietary="Vegetarian",
         description="Black lentils and kidney beans simmered overnight with butter and cream.",
         ingredients=["black lentils", "kidney beans", "butter", "cream", "tomato"],
         allergens=["dairy"]),
    dict(name="Chana Masala", price=1150, portion="350 g, serves 1", spice="Medium", dietary="Vegan",
         description="Chickpeas cooked with onion, tomato and dried pomegranate seeds.",
         ingredients=["chickpeas", "onion", "tomato", "ginger", "dried pomegranate seeds", "sunflower oil"],
         allergens=[]),
]

# Short one-line items on page 3 (not counted as full menu items in the PDF layout).
BREADS_AND_SIDES = [
    dict(name="Plain Naan", price=150, dietary="Vegetarian", allergens=["gluten", "dairy"]),
    dict(name="Garlic Naan", price=250, dietary="Vegetarian", allergens=["gluten", "dairy"]),
    dict(name="Tandoori Roti", price=100, dietary="Vegan", allergens=["gluten"]),
    dict(name="Steamed Basmati Rice", price=450, dietary="Vegan", allergens=[]),
    dict(name="Mint Raita", price=250, dietary="Vegetarian", allergens=["dairy"]),
]

DESSERTS = [
    dict(name="Gulab Jamun", price=550, serving="3 pieces", dietary="Vegetarian",
         description="Warm milk dumplings soaked in cardamom and rose syrup.",
         ingredients=["milk solids", "wheat flour", "sugar syrup", "cardamom", "rose water"],
         allergens=["dairy", "gluten"]),
    dict(name="Saffron Kheer", price=650, serving="1 bowl", dietary="Vegetarian",
         description="Slow-cooked rice pudding with saffron, topped with pistachio and almond.",
         ingredients=["rice", "milk", "sugar", "saffron", "pistachio", "almond"],
         allergens=["dairy", "nuts"]),
    dict(name="Gajar ka Halwa", price=750, serving="1 bowl", dietary="Vegetarian",
         description="Grated carrot pudding with ghee and khoya. Seasonal: available November to February only.",
         ingredients=["carrot", "milk", "ghee", "khoya", "sugar", "cashew nuts"],
         allergens=["dairy", "nuts"]),
    dict(name="Kulfi Falooda", price=850, serving="1 glass", dietary="Vegetarian",
         description="Pistachio kulfi served over vermicelli, basil seeds and rose syrup.",
         ingredients=["kulfi (milk, pistachio)", "wheat vermicelli", "basil seeds", "rose syrup"],
         allergens=["dairy", "nuts", "gluten"]),
    dict(name="Mango Sorbet", price=600, serving="2 scoops", dietary="Vegan",
         description="Dairy-free sorbet made from Sindhri mangoes.",
         ingredients=["mango pulp", "sugar", "lime juice"],
         allergens=[]),
]

BEVERAGES = [
    dict(name="Mint Lemonade", price=450, serving="400 ml", dietary="Vegan",
         description="Fresh lemon juice blended with mint and crushed ice.",
         ingredients=["lemon", "mint", "sugar", "ice"], allergens=[]),
    dict(name="Sweet Lassi", price=450, serving="400 ml", dietary="Vegetarian",
         description="Chilled churned yogurt drink, also available salted on request.",
         ingredients=["yogurt", "milk", "sugar"], allergens=["dairy"]),
    dict(name="Mango Lassi", price=550, serving="400 ml", dietary="Vegetarian",
         description="Yogurt drink blended with mango pulp.",
         ingredients=["yogurt", "mango pulp", "milk", "sugar"], allergens=["dairy"]),
    dict(name="Kashmiri Chai", price=500, serving="1 cup", dietary="Vegetarian",
         description="Pink tea brewed with green tea leaves, topped with crushed nuts.",
         ingredients=["green tea leaves", "milk", "baking soda", "pistachio", "almond"], allergens=["dairy", "nuts"]),
    dict(name="Doodh Patti Chai", price=350, serving="1 cup", dietary="Vegetarian",
         description="Strong black tea boiled in milk with cardamom.",
         ingredients=["black tea", "milk", "cardamom", "sugar"], allergens=["dairy"]),
    dict(name="Fresh Lime Soda", price=400, serving="330 ml", dietary="Vegan",
         description="Fresh lime with soda water, served sweet or salted.",
         ingredients=["lime", "soda water", "sugar or salt"], allergens=[]),
]
OTHER_DRINKS = "Soft drinks (330 ml can) PKR 250. Mineral water (1.5 litre) PKR 200."

# --------------------------------------------------------------------------
# Page 5: Policies
# --------------------------------------------------------------------------
POLICIES = {
    "page": 5,
    "Delivery area": [
        "We deliver within an 8 km radius of the restaurant in Lahore.",
        "Areas covered: Gulberg, DHA Phases 1 to 5, Model Town, Garden Town, Cantt, Johar Town and Faisal Town.",
        "Orders outside the 8 km radius cannot be delivered, but self-pickup is available.",
        "Delivery hours are 12:30 PM to 10:30 PM every day.",
    ],
    "Delivery fee and minimum order": [
        "The minimum order for delivery is PKR 1,500.",
        "Delivery fee is PKR 150 for distances up to 3 km and PKR 250 for 3 to 8 km.",
        "Delivery is free for orders above PKR 5,000.",
    ],
    "Delivery time": [
        "Standard delivery time is 45 to 60 minutes.",
        "During peak hours (Friday and Saturday, 7:30 PM to 10:30 PM) and during rain, delivery may take up to 75 minutes.",
        "Orders can be placed by phone, WhatsApp or on our website.",
    ],
    "Refund and cancellation policy": [
        "Orders can be cancelled free of charge within 5 minutes of placing them.",
        "After food preparation has started, a cancellation charge of 50 percent of the order value applies.",
        "Orders cannot be cancelled once they have been dispatched for delivery.",
        "Wrong, missing or damaged items must be reported within 2 hours of delivery with a photo; we will "
        "replace the item or give a full refund for that item.",
        "Card and digital wallet refunds are returned to the original payment method within 5 to 7 business days. "
        "Cash orders are refunded by bank transfer or as store credit within 3 business days.",
        "We do not give refunds for change of mind or spice preference when the dish matches the menu description.",
    ],
    "Payment methods": [
        "We accept cash, Visa and Mastercard debit and credit cards, JazzCash, Easypaisa and bank transfer.",
        "Card payment on delivery is available on request when placing the order.",
        "Prices on this menu exclude Punjab sales tax: 16 percent on cash payments and 5 percent on card or digital payments.",
    ],
    "Catering": [
        "We cater events in Lahore for 30 to 500 guests.",
        "Per-head packages: Silver PKR 2,800, Gold PKR 3,800 and Saffron Royal PKR 5,200.",
        "A live BBQ station can be added for PKR 45,000.",
        "Catering must be booked at least 7 days in advance with a 30 percent advance payment. "
        "The advance is non-refundable if the event is cancelled less than 72 hours before it starts.",
    ],
    "Loyalty program": [
        "Our loyalty program is called Saffron Circle. Sign up for free with your mobile number.",
        "Members earn 1 point for every PKR 100 spent. 100 points can be redeemed for PKR 500 off.",
        "Points expire 12 months after they are earned.",
        "Members get a free dessert during their birthday month.",
        "Members who spend PKR 50,000 or more in a calendar year become Gold members and get 10 percent off dine-in bills.",
        "Loyalty discounts cannot be combined with other promotions.",
    ],
}


# ==========================================================================
# PDF rendering
# ==========================================================================
def fmt_pkr(v: int) -> str:
    return f"PKR {v:,}"


def styles():
    base = dict(fontName="Helvetica", alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=4),
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, spaceBefore=2, spaceAfter=6),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("body", fontSize=9.5, leading=12.2, spaceAfter=4, **base),
        "item": ParagraphStyle("item", fontSize=9, leading=11.2, spaceAfter=5, **base),
        "item_compact": ParagraphStyle("item_compact", fontSize=8.8, leading=10.6, spaceAfter=3, **base),
        "body_small": ParagraphStyle("body_small", fontSize=8.8, leading=10.8, spaceAfter=3, **base),
        "note": ParagraphStyle("note", fontName="Helvetica-Oblique", fontSize=8.5, leading=10.5, spaceAfter=4),
    }


def item_paragraph(it: dict, st, with_portion: bool = False, compact: bool = False) -> Paragraph:
    """One paragraph per item so the chunker can split cleanly on items.

    compact=True puts the tags on the name line (used on the dense page 4).
    """
    if "price_variants" in it:
        price = "; ".join(f"{k} {fmt_pkr(v)}" for k, v in it["price_variants"].items())
    else:
        price = fmt_pkr(it["price"])
    head = f"<b>{it['name']}</b> - {price}"
    if it.get("signature"):
        head += " (Chef's signature dish)"
    tags = [f"Tags: {it['dietary']}"]
    if with_portion:
        tags += [f"Portion: {it['portion']}", f"Spice level: {it['spice']}"]
    else:
        tags.append(f"Serving: {it['serving']}")
    body = [f"Description: {it['description']}", f"Ingredients: {', '.join(it['ingredients'])}."]
    if compact:
        lines = [" | ".join([head] + tags)] + body
    else:
        lines = [head] + body + [" | ".join(tags)]
    return Paragraph("<br/>".join(lines), st["item_compact" if compact else "item"])


def allergen_sentences() -> list[str]:
    """Plain-sentence allergen info, grouped by menu section."""
    groups = [("Starters and soups", STARTERS), ("Main courses", MAINS),
              ("Breads and sides", BREADS_AND_SIDES), ("Desserts", DESSERTS), ("Beverages", BEVERAGES)]
    out = []
    for label, items in groups:
        with_a = [f"{i['name']} contains: {', '.join(i['allergens'])}." for i in items if i["allergens"]]
        without = [i["name"] for i in items if not i["allergens"]]
        s = f"{label}: " + " ".join(with_a)
        if without:
            s += f" {', '.join(without)} {'contains' if len(without) == 1 else 'contain'} none of the listed allergens."
        out.append(s)
    return out


def build_story(st) -> list:
    s = []
    # ---- Page 1
    s += [Paragraph(RESTAURANT_NAME, st["title"]),
          Paragraph(f"{ABOUT['tagline']} - Menu and Guest Information", st["h2"]),
          Paragraph("About the restaurant", st["h1"]),
          Paragraph(ABOUT["story"], st["body"]),
          Paragraph(f"Seating capacity: {ABOUT['seating_capacity']} guests. Facilities: {ABOUT['facilities']}", st["body"]),
          Paragraph("Address", st["h2"]),
          Paragraph(f"{ABOUT['address']}. Landmark: {ABOUT['landmark']}.", st["body"]),
          Paragraph("Opening hours", st["h2"])]
    for day, hrs in ABOUT["opening_hours"].items():
        s.append(Paragraph(f"{day}: {hrs}.", st["body"]))
    s += [Paragraph(f"Weekend breakfast is served {ABOUT['weekend_breakfast']}.", st["body"]),
          Paragraph(f"The kitchen takes last orders {ABOUT['kitchen_last_order']}.", st["body"]),
          Paragraph(f"Holidays: {ABOUT['holiday_closure']}.", st["body"]),
          Paragraph("Contact", st["h2"]),
          Paragraph(f"Phone: {ABOUT['phone']}. WhatsApp: {ABOUT['whatsapp']}. "
                    f"Email: {ABOUT['email']}. Website: {ABOUT['website']}.", st["body"]),
          Paragraph("Reservations", st["h2"])]
    s += [Paragraph(r, st["body"]) for r in ABOUT["reservations"]]
    s.append(PageBreak())

    # ---- Page 2
    s += [Paragraph("Starters and Soups", st["h1"]),
          Paragraph("All prices are in Pakistani Rupees (PKR) per serving.", st["note"])]
    s += [item_paragraph(i, st) for i in STARTERS]
    s.append(PageBreak())

    # ---- Page 3
    s += [Paragraph("Main Courses", st["h1"]),
          Paragraph("Spice levels: Mild, Medium, Medium-Hot, Hot. Spice can be adjusted on request.", st["note"])]
    s += [item_paragraph(i, st, with_portion=True) for i in MAINS]
    s.append(Paragraph("Breads and Sides", st["h2"]))
    s.append(Paragraph(" ".join(f"{b['name']} {fmt_pkr(b['price'])} ({b['dietary']})." for b in BREADS_AND_SIDES),
                       st["body"]))
    s.append(PageBreak())

    # ---- Page 4
    s.append(Paragraph("Desserts", st["h1"]))
    s += [item_paragraph(i, st, compact=True) for i in DESSERTS]
    s.append(Paragraph("Beverages", st["h1"]))
    s += [item_paragraph(i, st, compact=True) for i in BEVERAGES]
    s.append(Paragraph(OTHER_DRINKS, st["body_small"]))
    s.append(Paragraph("Allergen Information", st["h1"]))
    s.append(Paragraph(
        "Our kitchen handles gluten, dairy, nuts, egg, fish, soy and mustard. We cannot guarantee that any dish "
        "is completely free of traces. Please tell our staff about any allergy before ordering.", st["body_small"]))
    s += [Paragraph(x, st["body_small"]) for x in allergen_sentences()]
    s.append(PageBreak())

    # ---- Page 5
    s.append(Paragraph("Policies", st["h1"]))
    for heading, lines in POLICIES.items():
        if heading == "page":
            continue
        s.append(Paragraph(heading, st["h2"]))
        s.append(Paragraph(" ".join(lines), st["body"]))
    return s


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawString(2 * cm, 1.2 * cm, f"{RESTAURANT_NAME} - Page {doc.page} of {TOTAL_PAGES}")
    canvas.restoreState()


# ==========================================================================
# Facts JSON (for dataset + evaluation)
# ==========================================================================
def build_facts() -> dict:
    def items(lst, section, page, kind):
        out = []
        for i in lst:
            d = {"name": i["name"], "section": section, "page": page, "price_pkr": i["price"],
                 "dietary": i["dietary"], "allergens": i["allergens"], "allergen_page": 4}
            for k in ("price_variants", "description", "ingredients", "serving", "portion", "spice", "signature"):
                if k in i:
                    d["spice_level" if k == "spice" else k] = i[k]
            d["kind"] = kind
            out.append(d)
        return out

    menu = (items(STARTERS, "Starters and Soups", 2, "full")
            + items(MAINS, "Main Courses", 3, "full")
            + items(BREADS_AND_SIDES, "Breads and Sides", 3, "side")
            + items(DESSERTS, "Desserts", 4, "full")
            + items(BEVERAGES, "Beverages", 4, "full"))
    return {
        "restaurant_name": RESTAURANT_NAME,
        "currency": "PKR",
        "total_pages": TOTAL_PAGES,
        "page_topics": {"1": "About, address, opening hours, contact, reservations",
                        "2": "Starters and soups", "3": "Main courses, breads and sides",
                        "4": "Desserts, beverages, allergen information", "5": "Policies"},
        "about": ABOUT,
        "menu_items": menu,
        "other_drinks": {"text": OTHER_DRINKS, "page": 4},
        "allergen_sentences": {"page": 4, "sentences": allergen_sentences()},
        "policies": POLICIES,
        # Things deliberately NOT in the PDF: the assistant must refuse these.
        "not_on_menu": ["sushi", "pizza", "alcohol", "beer", "wine", "burgers", "pasta", "ramen", "pork"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pdf_path = out / "saffron_table_menu.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                            title=f"{RESTAURANT_NAME} Menu", author=RESTAURANT_NAME)
    doc.build(build_story(styles()), onFirstPage=footer, onLaterPages=footer)

    facts_path = out / "menu_facts.json"
    facts_path.write_text(json.dumps(build_facts(), indent=2, ensure_ascii=True) + "\n")
    n_full = sum(1 for m in build_facts()["menu_items"] if m["kind"] == "full")
    print(f"Wrote {pdf_path} and {facts_path} ({n_full} full menu items + {len(BREADS_AND_SIDES)} sides)")


if __name__ == "__main__":
    main()
