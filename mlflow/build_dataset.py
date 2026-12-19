"""Build the LoRA training set and a held-out eval set (chat format, JSONL).

Every example is built EXACTLY like a serving-time request:
  system  = app.rag.prompts.system_prompt()       (same rules the app sends)
  user    = CONTEXT (top-k chunks retrieved by the real MiniLM retriever from the PDF) + QUESTION
  assistant = grounded answer with "(Page N)" citations, or the exact refusal sentence
Answers are generated from data/menu_facts.json (single source of truth), so they are correct.
If retrieval misses the chunk that holds the answer, the gold chunk replaces the last retrieved
one: the model should never learn to answer without the facts being in its context.

About 20% of the examples are refusals (items/facts that are not in the menu). The key
refusal test questions (sushi, pizza, alcohol) are kept for the EVAL set only, so eval
measures generalisation instead of memorisation.

Usage: python mlflow/build_dataset.py          -> mlflow/data/train.jsonl, mlflow/data/eval.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.rag.pdf_chunker import chunk_pdf  # noqa: E402
from app.rag.prompts import build_messages, refusal_text  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from app.rag.types import RetrievedChunk  # noqa: E402
from app.rag.vector_store import InMemoryStore  # noqa: E402

SEED = 42
N_TRAIN_ANSWER, N_EVAL_ANSWER = 64, 20
OUT = ROOT / "mlflow" / "data"


def pkr(v: int) -> str:
    return f"PKR {v:,}"


def qa(question, answer, pages, must, kind="answer"):
    return {"question": question, "answer": answer, "pages": pages, "must_contain": must, "type": kind}


# ------------------------------------------------------------------ menu-item questions
def item_questions(it: dict) -> list[dict]:
    n, p, out = it["name"], it["page"], []
    if "price_variants" in it:
        parts = [f"{pkr(v)} for {k[0].lower() + k[1:]}" for k, v in it["price_variants"].items()]
        price_ans = f"The {n} costs {' and '.join(parts)} (Page {p})."
    else:
        size = it.get("serving") or it.get("portion")
        price_ans = f"The {n} costs {pkr(it['price_pkr'])}" + (f" for {size}" if size else "") + f" (Page {p})."
    out.append(qa(random.choice([f"How much is the {n}?", f"What is the price of the {n}?",
                                 f"How much does the {n} cost?"]), price_ans, [p], [f"{it['price_pkr']:,}"]))
    if it["kind"] == "side":
        return out

    out.append(qa(random.choice([f"What is in the {n}?", f"What are the ingredients of the {n}?"]),
                  f"The {n} is made with {', '.join(it['ingredients'])} (Page {p}).", [p], [it["ingredients"][0]]))

    d = it["dietary"]
    if d == "Vegan":
        diet_ans = f"Yes, the {n} is vegan, so it is also suitable for vegetarians (Page {p})."
    elif d == "Vegetarian":
        diet_ans = f"Yes, the {n} is vegetarian (Page {p})."
    else:
        diet_ans = f"No, the {n} is non-vegetarian (Page {p})."
    out.append(qa(f"Is the {n} vegetarian?", diet_ans, [p], [d.lower().split("-")[-1]]))

    al = it["allergens"]
    if random.random() < 0.5:
        out.append(qa(f"What allergens are in the {n}?",
                      f"The {n} contains: {', '.join(al)} (Page 4)." if al
                      else f"The {n} contains none of the listed allergens (Page 4).", [4], al or ["none"]))
    else:
        target = random.choice(["nuts", "dairy", "gluten"])
        if target in al:
            ans = f"Yes, the {n} contains {target}. Its allergens are: {', '.join(al)} (Page 4)."
        else:
            ans = f"No, the {n} does not contain {target}" + (
                f". Its allergens are: {', '.join(al)} (Page 4)." if al else
                f"; it contains none of the listed allergens (Page 4).")
        out.append(qa(f"Does the {n} contain {target}?", ans, [4], [target]))

    if "spice_level" in it:
        out.append(qa(f"How spicy is the {n}?", f"The {n} has a {it['spice_level']} spice level, and spice can "
                      f"be adjusted on request (Page {p}).", [p], [it["spice_level"]]))
        out.append(qa(f"How big is a portion of the {n}?", f"Portion size for the {n}: {it['portion']} (Page {p}).",
                      [p], [it["portion"].split(",")[0]]))
    return out


# ------------------------------------------------------------------ about / policy questions
def info_questions(f: dict) -> list[dict]:
    a, h, R = f["about"], f["about"]["opening_hours"], f["restaurant_name"]
    return [
        qa("What time do you open on Friday?", f"On Friday we are open {h['Friday']} (Page 1).", [1], ["2:00 PM"]),
        qa("What are your opening hours from Monday to Thursday?",
           f"From Monday to Thursday we are open {h['Monday to Thursday']} (Page 1).", [1], ["11:00 PM"]),
        qa("How late are you open on Saturday?", f"On Saturday and Sunday we are open {h['Saturday and Sunday']} "
           "(Page 1).", [1], ["12:00 AM"]),
        qa("Do you serve breakfast?", f"Yes, weekend breakfast is served {a['weekend_breakfast']} (Page 1).", [1],
           ["9:00 AM"]),
        qa("When does the kitchen take last orders?", f"The kitchen takes last orders {a['kitchen_last_order']} "
           "(Page 1).", [1], ["30 minutes"]),
        qa("Are you open on Eid?", f"{a['holiday_closure']} (Page 1).", [1], ["Eid"]),
        qa(f"Where is {R} located?", f"{R} is at {a['address']}, {a['landmark'][0].lower() + a['landmark'][1:]} "
           "(Page 1).", [1], ["Gulberg"]),
        qa("What is your phone number?", f"You can call us on {a['phone']} or WhatsApp {a['whatsapp']} (Page 1).",
           [1], [a["phone"]]),
        qa("What is your email address?", f"Our email is {a['email']} (Page 1).", [1], [a["email"]]),
        qa("How do I book a table for 15 people?", "Groups of more than 12 guests must book at least 48 hours in "
           "advance and pay a deposit of PKR 5,000, which is adjusted in the final bill (Page 1).", [1], ["48 hours"]),
        qa("How long will you hold my reserved table?", "Reserved tables are held for 15 minutes after the booking "
           "time (Page 1).", [1], ["15 minutes"]),
        qa("Do you have a private dining room?", f"Yes, the private dining room seats up to "
           f"{a['private_dining_room_capacity']} guests. Book it at least 3 days in advance; the minimum spend is "
           "PKR 40,000 (Page 1).", [1], ["20 guests"]),
        qa("Is your meat halal?", f"Yes, all meat served at {R} is 100 percent halal certified (Page 1).", [1],
           ["halal"]),
        qa("Do you have parking?", "Yes, we offer free valet parking (Page 1).", [1], ["valet"]),
        qa("Which areas do you deliver to?", "We deliver within an 8 km radius in Lahore: Gulberg, DHA Phases 1 to 5, "
           "Model Town, Garden Town, Cantt, Johar Town and Faisal Town (Page 5).", [5], ["8 km"]),
        qa("What is the minimum order for delivery?", "The minimum order for delivery is PKR 1,500 (Page 5).", [5],
           ["1,500"]),
        qa("How much is the delivery fee?", "Delivery costs PKR 150 for up to 3 km and PKR 250 for 3 to 8 km. "
           "Delivery is free for orders above PKR 5,000 (Page 5).", [5], ["150"]),
        qa("How long does delivery take?", "Standard delivery takes 45 to 60 minutes, and up to 75 minutes at peak "
           "times (Friday and Saturday, 7:30 PM to 10:30 PM) and during rain (Page 5).", [5], ["45 to 60"]),
        qa("Can I cancel my order?", "Yes, free of charge within 5 minutes of ordering. After preparation has "
           "started a 50 percent charge applies, and dispatched orders cannot be cancelled (Page 5).", [5],
           ["5 minutes"]),
        qa("What if an item is missing from my delivery?", "Report wrong, missing or damaged items within 2 hours "
           "of delivery with a photo, and we will replace the item or refund it in full (Page 5).", [5], ["2 hours"]),
        qa("How long do card refunds take?", "Card and digital wallet refunds are returned to the original payment "
           "method within 5 to 7 business days (Page 5).", [5], ["5 to 7"]),
        qa("Do you accept JazzCash?", "Yes. We accept cash, Visa and Mastercard cards, JazzCash, Easypaisa and bank "
           "transfer (Page 5).", [5], ["JazzCash"]),
        qa("Are taxes included in the menu prices?", "No. Prices exclude Punjab sales tax: 16 percent on cash "
           "payments and 5 percent on card or digital payments (Page 5).", [5], ["16 percent"]),
        qa("Do you cater weddings?", "Yes, we cater events in Lahore for 30 to 500 guests. Packages per head: "
           "Silver PKR 2,800, Gold PKR 3,800 and Saffron Royal PKR 5,200 (Page 5).", [5], ["2,800"]),
        qa("How far in advance must catering be booked?", "Catering must be booked at least 7 days in advance with "
           "a 30 percent advance payment (Page 5).", [5], ["7 days"]),
        qa("How does the loyalty program work?", "Saffron Circle members earn 1 point for every PKR 100 spent, and "
           "100 points can be redeemed for PKR 500 off (Page 5).", [5], ["100 points"]),
        qa("Do loyalty points expire?", "Yes, points expire 12 months after they are earned (Page 5).", [5],
           ["12 months"]),
        qa("Do I get anything on my birthday?", "Saffron Circle members get a free dessert during their birthday "
           "month (Page 5).", [5], ["birthday"]),
    ]


# ------------------------------------------------------------------ refusals (not in the PDF)
REFUSE_TRAIN = [
    "Do you have pasta?", "Can I get a beef burger?", "Do you serve ramen?", "Is there a steak on the menu?",
    "Do you sell tacos?", "Do you serve wine?", "Can I order a beer?", "Do you have pork ribs?",
    "Is the Chicken Karahi organic?", "Do you have a kids menu?", "Can I bring my dog?", "Do you sell gift cards?",
    "Do you have outdoor seating?", "How many calories are in the Butter Chicken?", "Do you serve fresh salmon?",
    "What is the capital of France?",
]
REFUSE_EVAL = [
    "Do you serve sushi?", "Can I order a pepperoni pizza?", "Do you sell alcohol?",
    "Do you have vegan cheesecake?", "How many calories are in the Gulab Jamun?", "Do you offer a student discount?",
]


def to_example(q: dict, retriever: Retriever, all_chunks: list, name: str) -> tuple[dict, bool]:
    chunks = retriever.retrieve(q["question"]).chunks
    swapped = False
    if q["type"] == "answer":
        def has(c):
            return c.page in q["pages"] and all(m.lower() in c.text.lower() for m in q["must_contain"][:1])
        if not any(has(c) for c in chunks):
            gold = next((c for c in all_chunks if has(c)), None)
            if gold:
                chunks = chunks[:-1] + [RetrievedChunk(gold.chunk_id, gold.text, gold.page, gold.section, 0.0)]
                swapped = True
    msgs = build_messages(q["question"], chunks, name)
    msgs.append({"role": "assistant", "content": q["answer"]})
    meta = {k: q[k] for k in ("question", "type", "pages", "must_contain")}
    meta["context_pages"] = [c.page for c in chunks]
    return {"messages": msgs, "meta": meta}, swapped


def main() -> None:
    random.seed(SEED)
    s = get_settings()
    facts = json.loads((ROOT / "data" / "menu_facts.json").read_text())
    name = facts["restaurant_name"]

    answerable = info_questions(facts)
    for it in facts["menu_items"]:
        answerable += item_questions(it)
    random.shuffle(answerable)
    # Stratify: make sure eval has policy/about questions, not only menu items.
    info = [q for q in answerable if q["pages"][0] in (1, 5)]
    menu = [q for q in answerable if q["pages"][0] not in (1, 5)]
    eval_ans = info[:7] + menu[:N_EVAL_ANSWER - 7]
    train_ans = (info[7:] + menu[N_EVAL_ANSWER - 7:])[:N_TRAIN_ANSWER]

    ref = refusal_text(name)
    train_q = train_ans + [qa(q, ref, [], [], "refusal") for q in REFUSE_TRAIN]
    eval_q = eval_ans + [qa(q, ref, [], [], "refusal") for q in REFUSE_EVAL]
    random.shuffle(train_q)

    from app.rag.embeddings import SentenceTransformerEmbedder
    chunks = chunk_pdf(s.pdf_path)
    emb = SentenceTransformerEmbedder(s.embedding_model)
    store = InMemoryStore()
    store.upsert(chunks, emb.embed([c.text for c in chunks]))
    retriever = Retriever(emb, store, top_k=s.top_k, threshold=s.similarity_threshold)

    OUT.mkdir(parents=True, exist_ok=True)
    for split, qs in (("train", train_q), ("eval", eval_q)):
        swaps = 0
        with open(OUT / f"{split}.jsonl", "w") as fh:
            for q in qs:
                ex, sw = to_example(q, retriever, chunks, name)
                swaps += sw
                fh.write(json.dumps(ex, ensure_ascii=True) + "\n")
        n_ref = sum(q["type"] == "refusal" for q in qs)
        print(f"{split}: {len(qs)} examples, {n_ref} refusals ({n_ref / len(qs):.0%}), "
              f"gold chunk swapped in for {swaps}")


if __name__ == "__main__":
    main()
