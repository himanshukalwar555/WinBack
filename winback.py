"""Day 9: draft a personal win-back email with the Gemini API (free tier).

Needs the GEMINI_API_KEY environment variable (from Google AI Studio).
GEMINI_MODEL is optional; set it to any model your free tier lists.
"""
import json
import os
import re
import time

import requests

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OFFER = "free delivery on their next order"   # roughly matches the £5 offer cost


# Phrases that make claims we cannot back up. Checked after every draft.
BANNED = {
    r"\bover the years\b|\bfor years\b|\bthe time we'?ve shared\b": "how long they have been a customer",
    r"\bcheckout\b|\bcode\b|\bautomatically\b|\bapplied\b": "how the offer is redeemed",
    r"\bsmall team\b|\bnew collection|\blatest collection|\bin stock\b": "claims about the company",
    r"\bwholesale\b|\byour (shop|store|business)\b|\bretailer\b": "guesses about their business",
    r"\b\d+\s?%|\bdiscount\b|\bvoucher\b": "an offer other than free delivery",
}


def problems(email: dict) -> list:
    """Return what the draft claims that it should not (empty list = clean)."""
    text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
    return [why for pattern, why in BANNED.items() if re.search(pattern, text)]


class EmailError(Exception):
    """A friendly message to show instead of a crash."""


def build_prompt(c: dict) -> str:
    reasons = [r for r in (c.get("reason_1"), c.get("reason_2"), c.get("reason_3")) if r]
    return f"""You write short, warm retention emails for a UK online gift-ware shop.

Customer facts (do not mention numbers, scores or that a model was used):
- Past orders: {int(c["orders"])}
- Days since last order: {int(c["recency_days"])}
- Lifetime spend: about £{float(c["spend"]):,.0f}
- Signals behind their churn risk: {", ".join(reasons) or "none"}

Write an email that:
- Greets them as "Hello," (we do not know their name)
- Does not guess who they are or what business they run (shop, retailer, wholesale)
- Does not say how long they have been a customer
- Does not describe how the offer is applied or redeemed (no codes, no checkout details)
- Makes no claims about the company (team size, new collections, stock)
- Thanks them for past orders and gently invites them back
- Offers exactly one thing: {OFFER}. Do not invent any other discount or promise
- Is under 120 words, friendly and not pushy, in British English
- Ends with "The Customer Team"

Return JSON with two keys: "subject" (under 8 words) and "body"."""


def _draft(customer: dict, timeout: int) -> dict:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise EmailError("AI emails are not set up yet (no GEMINI_API_KEY).")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    payload = {
        "contents": [{"parts": [{"text": build_prompt(customer)}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
    }
    for attempt in range(3):                  # retry briefly when Gemini is busy
        try:
            r = requests.post(URL.format(model=model), json=payload, timeout=timeout,
                              headers={"x-goog-api-key": key})
        except requests.RequestException:
            raise EmailError("Could not reach the AI service. Please try again.")
        if r.status_code not in (500, 503) or attempt == 2:
            break
        time.sleep(2 * (attempt + 1))
    if r.status_code in (500, 503):
        raise EmailError("The AI model is busy right now. Please try again in a minute.")
    if r.status_code == 404:
        raise EmailError(f"The AI model '{model}' was not found. Set GEMINI_MODEL to a "
                         "model listed in Google AI Studio.")
    if r.status_code in (400, 403):
        raise EmailError("The AI key was rejected. Check GEMINI_API_KEY.")
    if r.status_code == 429:
        raise EmailError("The free AI limit was reached. Please wait a minute and try again.")
    if r.status_code != 200:
        raise EmailError(f"The AI service returned an error ({r.status_code}).")
    try:
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        out = json.loads(text)
        return {"subject": str(out["subject"]).strip(), "body": str(out["body"]).strip()}
    except (KeyError, IndexError, ValueError, TypeError):
        raise EmailError("The AI reply was not in the expected format. Please try again.")


def generate_email(customer: dict, timeout: int = 30) -> dict:
    """Draft an email, check it, and redraft once if it makes claims it should not."""
    email = _draft(customer, timeout)
    issues = problems(email)
    if issues:
        email = _draft(customer, timeout)
        issues = problems(email)
    email["needs_review"] = issues
    return email
