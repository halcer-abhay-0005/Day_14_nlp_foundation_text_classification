"""Build the raw ticket dataset used for the Day 14 baseline.

The data is synthetic but written to behave like a real export from a support
desk: inconsistent label spellings, blanks, duplicates, a few contradictory
duplicates and a handful of genuinely ambiguous tickets.  Keeping the mess in
a raw file is deliberate -- Task A is an audit, and an audit needs something
to find.

Run:  python scripts/build_dataset.py
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "tickets_raw.csv"

rng = random.Random(SEED)

FIRST_NAMES = ["Maya", "Tom", "Priya", "Jonas", "Elena", "Sam", "Aisha", "Marco",
               "Grace", "Ravi", "Nina", "Owen", "Sofia", "Daniel", "Leah"]
PRODUCTS = ["standing desk", "monitor arm", "USB-C dock", "mechanical keyboard",
            "noise-cancelling headphones", "desk lamp", "ergonomic chair",
            "laptop stand", "webcam", "cable organizer"]
PLANS = ["Plus", "Plus Annual", "Business", "Starter"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def money() -> str:
    return f"${rng.choice([9, 12, 19, 24, 29, 39, 49, 59, 79, 99, 129])}.{rng.choice(['00', '99', '50', '95'])}"


def slot(name: str) -> str:
    if name == "order":
        return str(rng.randint(10000, 99999))
    if name == "amount":
        return money()
    if name == "amount2":
        return money()
    if name == "days":
        return str(rng.randint(3, 16))
    if name == "date":
        return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}"
    if name == "month":
        return rng.choice(MONTHS)
    if name == "name":
        return rng.choice(FIRST_NAMES)
    if name == "product":
        return rng.choice(PRODUCTS)
    if name == "product2":
        return rng.choice(PRODUCTS)
    if name == "plan":
        return rng.choice(PLANS)
    if name == "last4":
        return f"{rng.randint(1000, 9999)}"
    if name == "tracking":
        return f"1Z{rng.randint(100, 999)}AA{rng.randint(1000000000, 9999999999)}"
    if name == "error":
        return rng.choice(["ERR_5003", "E-1042", "code 4031", "ERR_UPLOAD", "500"])
    if name == "mb":
        return str(rng.choice([10, 20, 25, 50]))
    if name == "num":
        return str(rng.randint(2, 9))
    if name == "seats":
        return str(rng.choice([5, 10, 15, 20]))
    if name == "seats2":
        return str(rng.choice([3, 4, 6, 8]))
    if name == "time":
        return rng.choice(["9am", "11am", "2pm", "4pm"])
    if name == "version":
        return str(rng.randint(118, 124))
    if name == "years":
        return str(rng.randint(2, 6))
    raise KeyError(name)


def fill(template: str) -> str:
    import re

    return re.sub(r"\{(\w+)\}", lambda m: slot(m.group(1)), template)


CORES = {
    "billing": [
        "I was charged twice for order {order} and only received one confirmation email.",
        "My invoice for order {order} shows {amount} but the checkout page said {amount2}.",
        "There is a charge of {amount} on my card from you that I do not recognise.",
        "I updated my card last week but the renewal payment still failed.",
        "The discount code was accepted at checkout but I was charged the full price anyway.",
        "I need a VAT invoice for order {order} for our accounting records.",
        "My subscription renewed at {amount} instead of the {amount2} I was quoted.",
        "I cancelled the add-on but I am still being billed {amount} every month.",
        "The refund for my returned item has not appeared on my statement after {days} days.",
        "Why does my bill show a late fee when the payment went out on {date}?",
        "I was billed for a plan I downgraded from back in {month}.",
        "The payment page says my card is declined but my bank confirms the charge went through.",
        "I see two pending transactions of {amount} each and only one should exist.",
        "Our company account was charged in USD instead of EUR.",
        "Invoices are still going to my old billing email, please update it.",
        "The auto-renewal charged me even though I turned it off in settings.",
        "Can you explain the platform fee line on invoice INV-{order}?",
        "I paid part of order {order} with a gift card but the balance was charged to my card twice.",
        "My receipt for {month} is missing the tax breakdown.",
        "We were quoted an annual price but are being billed monthly at a higher rate.",
        "The refund was issued as store credit when I asked for it to go back to my card.",
        "I am being charged for {seats} seats but our team only has {seats2} people.",
        "Please stop the recurring payment on the card ending {last4}.",
        "The invoice address is wrong and our finance team has rejected it.",
        "I was charged a restocking fee that was not mentioned on the return page.",
        "The price on my renewal quote does not match what was taken from my account this morning.",
        "I have been charged twice for the same month of the {plan} plan.",
        "Our purchase order number is missing from the invoice so procurement will not pay it.",
        "The currency switched to GBP on my last invoice without any notice.",
        "The referral credit I was promised in {month} never appeared on my account.",
    ],
    "account_access": [
        "I cannot log in, the app says my password is incorrect even after I reset it.",
        "The password reset email never arrives, I have checked spam three times.",
        "My account is locked after {num} failed login attempts and I cannot unlock it.",
        "The 2FA code from my authenticator app is always rejected.",
        "I lost my phone and now I cannot get past two-factor authentication.",
        "I changed my email address and the verification link still goes to the old inbox.",
        "Our SSO login loops back to the sign-in page and never opens the dashboard.",
        "I was removed from the workspace by mistake and cannot rejoin.",
        "The admin on our account left the company and we cannot transfer ownership.",
        "I keep getting session expired every few minutes and have to log in again.",
        "My colleague can see the project but I get an access denied error.",
        "I created a second account with my work email by accident and need it merged.",
        "The magic link in the email says it has already been used.",
        "I cannot accept the invite, it says the invitation expired.",
        "After the update the login screen is blank on my iPhone.",
        "I forgot which email I signed up with, my name is {name}.",
        "The password form rejects my new password even though it meets every rule shown.",
        "Please remove the phone number from my 2FA, I no longer have that SIM.",
        "I can log in on the website but not in the desktop app.",
        "My account was flagged for suspicious activity and I cannot verify it.",
        "The forgot password page returns a 500 error.",
        "I need to add a second admin but the invite button is greyed out.",
        "I am locked out of the admin console after changing my password.",
        "The verification SMS arrives so late that the code has already expired.",
        "I cannot switch to the new login system, it says my account already exists.",
        "Our team uses a shared mailbox and the invite only works for one person.",
        "The QR code for setting up 2FA will not scan.",
        "My user role changed by itself and now I cannot approve expenses.",
        "I need to take over an account registered under a colleague who has left.",
        "The login page keeps redirecting me to a page that does not exist.",
    ],
    "technical": [
        "The app crashes every time I open the reports tab.",
        "Sync is stuck at uploading and never finishes.",
        "I keep getting error {error} when I export to PDF.",
        "The dashboard takes over a minute to load and then times out.",
        "After the latest update the mobile app will not open past the splash screen.",
        "Uploads over {mb} MB fail with a network error.",
        "The API returns a 500 for every request to the v2 orders endpoint.",
        "My webhook stopped firing {days} days ago, nothing changed on our side.",
        "Search returns no results even for items I know exist.",
        "Charts show no data since this morning.",
        "Notifications arrive hours late or not at all.",
        "The Slack integration disconnected itself and reconnecting fails.",
        "CSV import says {num} rows imported but the table stays empty.",
        "The editor freezes when I paste text from Word.",
        "The time zone setting keeps resetting to UTC after I save.",
        "The desktop app shows a blank white window on launch.",
        "Bulk delete removed the files but the storage counter did not update.",
        "PDF export cuts off the last column of every table.",
        "I get a CORS error when calling the API from our frontend.",
        "The app logs me out whenever I open a second tab.",
        "Uploads work on wifi but fail on mobile data.",
        "The calendar view is off by one day since the clocks changed.",
        "Text in languages other than English shows as empty boxes.",
        "The save button does nothing and the console shows {error}.",
        "Our nightly job fails at the authentication step with a token error.",
        "The bulk edit silently drops every row after the first hundred.",
        "Filtering by tag returns results from other tags as well.",
        "The mobile app drains the battery even when it is closed.",
        "Attachments open in a new tab as a blank page.",
        "The page refreshes itself every few seconds while I am typing.",
    ],
    "shipping_delivery": [
        "My order {order} was supposed to arrive on {date} and tracking has not moved since.",
        "Tracking says delivered but nothing was left at my door.",
        "My package arrived with the box crushed and the item inside is broken.",
        "I received the wrong item, I ordered {product} and got {product2}.",
        "The shipping address on the confirmation is my old apartment.",
        "Can I change the delivery address before order {order} ships?",
        "The courier says they attempted delivery but nobody rang the bell.",
        "My order is {days} days late and chat support keeps closing the conversation.",
        "Only one of the two boxes in my order arrived.",
        "The delivery was left in the rain and the packaging is soaked through.",
        "I paid for express shipping but the order came a week late.",
        "The tracking number does not work on the carrier site.",
        "My parcel is stuck in customs and I have had no update for {days} days.",
        "The driver delivered to the wrong building and signed for it himself.",
        "I need the order before {date}, is there any way to speed it up?",
        "The item shipped to my billing address instead of the delivery address.",
        "My order has shown as processing for {days} days with no update.",
        "The package was returned to sender but I never got a reason or a refund.",
        "Two items are missing from the box, the packing slip lists three.",
        "Delivery keeps being rescheduled, this is the third date.",
        "The fragile sticker was ignored and the glass arrived shattered.",
        "I want to add a note for the courier to leave the parcel with the concierge.",
        "The order was split into two shipments and I only got tracking for one.",
        "My {month} subscription box never arrived.",
        "The delivery estimate changed three times after I paid for next-day.",
        "The parcel was left on the doorstep of a building with no secure entry.",
        "The courier marked my order as refused but I never spoke to anyone.",
        "My order was delivered to a neighbour and I have no idea which one.",
        "The tracking says it left the depot four days ago and then nothing.",
        "I received a delivery notification for an order I never placed.",
    ],
    "cancellation": [
        "I want to cancel my subscription, I am not using it enough to justify the price.",
        "Please cancel order {order}, I ordered it by mistake.",
        "I need to downgrade from the {plan} plan to the free tier at the end of this period.",
        "How do I cancel the trial so I am not charged next week?",
        "I have decided not to renew and would like confirmation in writing.",
        "Please close my account and delete my data.",
        "I want to cancel the add-on but keep the main subscription.",
        "We are moving to another vendor, please cancel our annual contract.",
        "I tried to cancel in settings but the button just reloads the page.",
        "Can I cancel just one item from order {order}?",
        "I want to stop the monthly box, the last two were disappointing.",
        "Please cancel the installation appointment I booked for {date}.",
        "I need to end the contract early, what are the fees?",
        "I cancelled last month but the subscription is still active.",
        "How much notice do you need for a cancellation?",
        "Please cancel the duplicate order, I only meant to buy one.",
        "I would rather pause than cancel, is that possible?",
        "Cancel the renewal and refund the unused months.",
        "I am closing the company and need all subscriptions terminated.",
        "The cancellation page gives me an error when I click confirm.",
        "Please cancel my membership effective immediately.",
        "I want to remove the extra storage plan from my account.",
        "I signed up by mistake with the wrong email, please cancel that account.",
        "Can I cancel before the trial ends and avoid the annual charge?",
        "I would like to cancel the warranty plan I added at checkout.",
        "Please stop my membership, the renewal is due in two days.",
        "I do not want the subscription anymore, please end it today.",
        "Our finance team will not approve the renewal, so cancel the contract.",
        "I need to reduce our plan from {seats} seats down to {seats2}.",
        "Please remove me from the mailing list and close the account.",
    ],
}

SECOND = {
    "billing": [
        "Can you check what happened?",
        "Please refund the difference.",
        "I have attached the receipt.",
        "This is the second time this month.",
        "Our finance close is on Friday so I need this sorted quickly.",
        "Happy to send a bank statement if that helps.",
    ],
    "account_access": [
        "I have tried a different browser and incognito mode.",
        "This started after the update on {date}.",
        "I have attached a screenshot of the error.",
        "Our whole team is affected.",
        "I need access before a client call at {time}.",
        "I already tried clearing cookies and the cache.",
    ],
    "technical": [
        "It worked fine last week.",
        "This happens for every user in our workspace.",
        "I have attached the console log.",
        "I already reinstalled the app.",
        "It is reproducible every time.",
        "The browser is Chrome {version} on macOS.",
    ],
    "shipping_delivery": [
        "Could you check with the carrier?",
        "I have attached photos of the box.",
        "I need a replacement or a refund.",
        "This was a gift and the date has passed.",
        "The tracking number is {tracking}.",
        "The courier told me to contact you instead.",
    ],
    "cancellation": [
        "Please confirm when it is done.",
        "I do not want to be charged again.",
        "Let me know if you need anything else from me.",
        "I have been a customer for {years} years but the product no longer fits.",
        "This should take effect at the end of the current period.",
        "I already cancelled once and it did not work.",
    ],
}

CLOSERS = [
    "", "", "",
    "Thanks.",
    "Please advise.",
    "Let me know what you need from me.",
    "This is blocking our month-end close.",
    "I would appreciate a quick reply.",
    "Sent from my iPhone",
]

# Tickets that are short, multi-intent or simply hard.  These are the ones we
# expect to show up in the error analysis, and a few carry a debatable label.
EDGE_CASES = [
    ("", "billing"),
    ("   ", "account_access"),
    (None, "technical"),
    ("n/a", "shipping_delivery"),
    ("help", "technical"),
    ("doesn't work", "technical"),
    ("2FA", "account_access"),
    ("Password", "account_access"),
    ("Subscription", "cancellation"),
    ("Where is my refund?", "billing"),
    ("I cancelled my plan last week but I was still charged today.", "billing"),
    ("Charged again after cancelling, please fix this.", "billing"),
    ("Can't log in to pay my invoice.", "account_access"),
    ("The app crashed while I was cancelling my subscription.", "technical"),
    ("My order never arrived and I want to cancel it.", "shipping_delivery"),
    ("The delivery was late so I want a refund on the shipping fee.", "shipping_delivery"),
    ("Please cancel and refund order 88213, the item arrived damaged.", "cancellation"),
    ("I was double charged for the same order and now the courier says it is lost.", "billing"),
    ("My invoice and my login are both broken, who do I talk to?", "billing"),
    ("Thinking about upgrading, what does the pro plan include?", "billing"),
    ("The package tracking link leads to a 404 page.", "shipping_delivery"),
    ("asdfasdf", "technical"),
    ("Ok", "account_access"),
    ("Cancel", "cancellation"),
]

# Label spellings a real export accumulates over time.
LABEL_SPELLINGS = {
    "billing": ["billing", "Billing", "Billing ", "BILLING", " billing"],
    "account_access": ["account_access", "Account Access", "account access", "Account access "],
    "technical": ["technical", "Technical", "Technical ", "TECHNICAL"],
    "shipping_delivery": ["shipping_delivery", "Shipping", "Shipping & Delivery", "shipping "],
    "cancellation": ["cancellation", "Cancellation", "cancellation ", "Cancellations"],
}

# Pairs of classes that a tired agent might confuse.  A small share of rows is
# relabelled this way to create realistic label noise.
CONFUSABLE = {
    "billing": "cancellation",
    "cancellation": "billing",
    "shipping_delivery": "cancellation",
    "technical": "account_access",
    "account_access": "technical",
}


def make_rows() -> list[dict]:
    rows = []
    for label, cores in CORES.items():
        n = 118 if label != "cancellation" else 108
        seen = set()
        attempts = 0
        while len(seen) < n and attempts < n * 40:
            attempts += 1
            core = fill(rng.choice(cores))
            second = fill(rng.choice(SECOND[label])) if rng.random() < 0.55 else ""
            closer = rng.choice(CLOSERS)
            text = " ".join(part for part in (core, second, closer) if part)
            if text in seen:
                continue
            seen.add(text)
            rows.append({"description": text, "label": label})

    for text, label in EDGE_CASES:
        rows.append({"description": text, "label": label})

    # Label noise: about 4% of generated rows get the neighbouring label.
    for row in rows:
        if rng.random() < 0.04 and row["label"] in CONFUSABLE:
            row["label"] = CONFUSABLE[row["label"]]

    rng.shuffle(rows)

    for i, row in enumerate(rows, start=1):
        row["ticket_id"] = f"TCK-{i:04d}"
        row["channel"] = rng.choice(["email", "email", "email", "chat", "web_form", "phone"])
        row["created_at"] = f"2026-{rng.randint(9, 11):02d}-{rng.randint(1, 28):02d}"
        row["description"] = "" if row["description"] is None else row["description"]
        row["label"] = rng.choice(LABEL_SPELLINGS[row["label"]])

    df = pd.DataFrame(rows, columns=["ticket_id", "description", "label", "channel", "created_at"])

    # Exact duplicates: the same ticket exported twice.
    dupes = df.sample(14, random_state=SEED)
    # Conflicting duplicates: same text, different label.  These are the ones
    # that make a "just drop duplicates" rule dangerous.
    conflicting = df.sample(6, random_state=SEED + 1).copy()
    conflicting["ticket_id"] = [f"TCK-{9000 + i}" for i in range(len(conflicting))]
    conflicting["label"] = [
        rng.choice([c for c in CORES if c != normaliseish(orig)])
        for orig in conflicting["label"]
    ]

    df = pd.concat([df, dupes, conflicting], ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED + 2).reset_index(drop=True)
    df["ticket_id"] = [f"TCK-{i:04d}" for i in range(1, len(df) + 1)]
    return df.to_dict("records")


def normaliseish(value: str) -> str:
    value = str(value).strip().lower().replace(" ", "_").replace("&", "")
    if value.startswith("billing"):
        return "billing"
    if value.startswith("account"):
        return "account_access"
    if value.startswith("technical"):
        return "technical"
    if value.startswith("shipping"):
        return "shipping_delivery"
    if value.startswith("cancel"):
        return "cancellation"
    return value


def main() -> None:
    df = pd.DataFrame(make_rows())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df)} rows to {OUT}")


if __name__ == "__main__":
    main()
