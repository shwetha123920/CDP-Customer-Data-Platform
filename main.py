from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional
from difflib import SequenceMatcher
import pandas as pd
import numpy as np
import re

app = FastAPI(title="CDP Customer Data Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).resolve().parent


def locate_file(filename: str) -> Path:
    candidates = [
        BASE / filename,
        BASE / "data" / "output" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


GOLDEN_FILE = locate_file("golden_customer_records.csv")
CUSTOMER_FILE = locate_file("customer_360_segmented.csv")
REVIEW_FILE = locate_file("duplicate_review_queue.csv")

SOURCE_FILE = next(
    (p for p in [
        BASE / "customer_source_records.csv",
        BASE / "data" / "raw" / "customer_source_records.csv",
    ] if p.exists()),
    BASE / "data" / "raw" / "customer_source_records.csv",
)

CLEAN_FILE = locate_file("cleaned_customer_records.csv")

golden = pd.read_csv(GOLDEN_FILE)
customer_360 = pd.read_csv(CUSTOMER_FILE)
review_queue = pd.read_csv(REVIEW_FILE)


class ReviewDecision(BaseModel):
    match_index: int
    reviewer: str = "CDP Reviewer"
    reason: str = ""


class NewCustomer(BaseModel):
    source_system: str
    full_name: str = Field(min_length=2, max_length=120)
    phone: Optional[str] = None
    email: Optional[str] = None
    address: Optional[str] = None
    pincode: Optional[str] = None
    outlet_id: Optional[str] = None
    marketing_opt_in: bool = False


def records(df):
    result = df.copy()
    result["match_index"] = result.index

    return result.astype(object).where(
        pd.notna(result), None
    ).to_dict("records")


def save_data():
    golden.to_csv(GOLDEN_FILE, index=False)
    customer_360.to_csv(CUSTOMER_FILE, index=False)
    review_queue.to_csv(REVIEW_FILE, index=False)


# ---------------- DATA CLEANING ----------------

def clean_text(value):
    if value is None or pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)

    return value


def clean_phone(value):
    if value is None or pd.isna(value):
        return ""

    digits = re.sub(
        r"\D", "", str(value).replace(".0", "")
    )

    return digits[-10:] if len(digits) >= 10 else digits


def clean_email(value):
    value = clean_text(value)
    value = re.sub(r"^mailto:", "", value)

    return value


def similarity(a, b):
    if not a or not b:
        return 0.0

    return round(
        100 * SequenceMatcher(None, a, b).ratio(), 2
    )


# ---------------- DUPLICATE MATCHING ----------------

def score_candidate(new_record, existing):

    name_score = similarity(
        new_record["clean_name"],
        clean_text(existing.get("full_name"))
    )

    phone_score = 100.0 if (
        new_record["clean_phone"]
        and new_record["clean_phone"]
        == clean_phone(existing.get("phone"))
    ) else 0.0

    email_score = 100.0 if (
        new_record["clean_email"]
        and new_record["clean_email"]
        == clean_email(existing.get("email"))
    ) else 0.0

    address_score = similarity(
        new_record["clean_address"],
        clean_text(existing.get("address"))
    )

    # Reconstructed scoring weights.
    overall = round(
        name_score * 0.20
        + phone_score * 0.30
        + email_score * 0.35
        + address_score * 0.15,
        2
    )

    return {
        "name_score": name_score,
        "phone_score": phone_score,
        "email_score": email_score,
        "address_score": address_score,
        "overall_score": overall,
    }


# ---------------- ID GENERATION ----------------

def next_id(series, prefix, width=5):

    nums = []

    for value in series.dropna().astype(str):
        match = re.search(r"(\d+)$", value)

        if match:
            nums.append(int(match.group(1)))

    return f"{prefix}{(max(nums) if nums else 0) + 1:0{width}d}"


# ---------------- SAVE SOURCE RECORD ----------------

def append_source_row(row):

    source_row = {
        "source_record_id": row["source_record_id"],
        "source_system": row["source_system"],
        "source_customer_ref": row["source_customer_ref"],
        "full_name_raw": row["full_name_raw"],
        "phone_raw": row["phone_raw"],
        "email_raw": row["email_raw"],
        "address_raw": row["address_raw"],
        "pincode_raw": row["pincode_raw"],
        "outlet_id": row["outlet_id"],
        "created_at": row["created_at"],
        "marketing_opt_in": row["marketing_opt_in"],
        "golden_customer_id": row["golden_customer_id"],
    }

    if SOURCE_FILE.exists():
        old = pd.read_csv(SOURCE_FILE)

        updated = pd.concat(
            [old, pd.DataFrame([source_row])],
            ignore_index=True
        )

        updated.to_csv(SOURCE_FILE, index=False)

    clean_row = {
        **source_row,
        "clean_name": row["clean_name"],
        "clean_phone": row["clean_phone"],
        "clean_email": row["clean_email"],
        "clean_address": row["clean_address"],
        "clean_pincode": row["clean_pincode"],
    }

    if CLEAN_FILE.exists():
        old_clean = pd.read_csv(CLEAN_FILE)

        updated_clean = pd.concat(
            [old_clean, pd.DataFrame([clean_row])],
            ignore_index=True
        )

        updated_clean.to_csv(CLEAN_FILE, index=False)


# ---------------- CUSTOMER 360 ----------------

def make_customer360_row(golden_row):

    row = {
        column: None
        for column in customer_360.columns
    }

    for key, value in golden_row.items():
        if key in row:
            row[key] = value

    defaults = {
        "total_orders": 0,
        "total_spend": 0.0,
        "avg_order_value": 0.0,
        "first_order_date": None,
        "last_order_date": None,
        "favourite_outlet_id": golden_row.get("outlet_id"),
        "preferred_channel": golden_row.get("source_systems"),
        "ticket_count": 0,
        "food_safety_complaints": 0,
        "recency_days": None,
        "segment": "NEW",
        "needs_review": False,
    }

    for key, value in defaults.items():
        if key in row and (
            row[key] is None or pd.isna(row[key])
        ):
            row[key] = value

    return row


# ---------------- GOLDEN RECORD MERGE ----------------

def merge_golden_records(a, b):

    global golden, customer_360

    ga = golden[
        golden["golden_customer_id"] == a
    ]

    gb = golden[
        golden["golden_customer_id"] == b
    ]

    ca = customer_360[
        customer_360["golden_customer_id"] == a
    ]

    cb = customer_360[
        customer_360["golden_customer_id"] == b
    ]

    if ga.empty or gb.empty or ca.empty or cb.empty:
        raise HTTPException(
            404,
            "One or both customer profiles could not be found"
        )

    merged_g = ga.iloc[0].copy()
    other_g = gb.iloc[0]

    ids = list(dict.fromkeys(
        str(merged_g.get("source_record_ids") or "").split(", ")
        + str(other_g.get("source_record_ids") or "").split(", ")
    ))

    ids = [
        x for x in ids
        if x and x.lower() != "nan"
    ]

    systems = list(dict.fromkeys(
        str(merged_g.get("source_systems") or "").split(", ")
        + str(other_g.get("source_systems") or "").split(", ")
    ))

    systems = [
        x for x in systems
        if x and x.lower() != "nan"
    ]

    merged_g["source_record_ids"] = ", ".join(ids)
    merged_g["source_record_count"] = len(ids)
    merged_g["source_systems"] = ", ".join(sorted(systems))

    for field in ["phone", "email", "address", "pincode"]:
        if (
            pd.isna(merged_g.get(field))
            or str(merged_g.get(field)).strip() in ("", "nan")
        ):
            merged_g[field] = other_g.get(field)

    merged_g["needs_review"] = False

    merged_c = ca.iloc[0].copy()
    other_c = cb.iloc[0]

    # Consolidate transactional and complaint metrics.
    for field in [
        "total_orders",
        "total_spend",
        "ticket_count",
        "food_safety_complaints"
    ]:

        if field in merged_c.index:

            current = pd.to_numeric(
                pd.Series([merged_c[field]]),
                errors="coerce"
            ).iloc[0]

            other_value = pd.to_numeric(
                pd.Series([other_c.get(field)]),
                errors="coerce"
            ).iloc[0]

            merged_c[field] = (
                (0 if pd.isna(current) else current)
                + (0 if pd.isna(other_value) else other_value)
            )

    if "avg_order_value" in merged_c.index:

        orders = merged_c.get("total_orders", 0) or 0
        spend = merged_c.get("total_spend", 0) or 0

        merged_c["avg_order_value"] = (
            float(spend) / float(orders)
            if float(orders)
            else 0.0
        )

    for field in [
        "source_record_ids",
        "source_systems",
        "source_record_count"
    ]:

        if field in merged_c.index:
            merged_c[field] = merged_g.get(field)

    for field in ["first_order_date", "last_order_date"]:

        if field in merged_c.index:

            dates = pd.to_datetime(
                [
                    merged_c.get(field),
                    other_c.get(field)
                ],
                errors="coerce"
            )

            dates = dates[~pd.isna(dates)]

            if len(dates):

                merged_c[field] = (
                    dates.min()
                    if field == "first_order_date"
                    else dates.max()
                )

    if "preferred_channel" in merged_c.index:
        merged_c["preferred_channel"] = merged_g.get(
            "source_systems"
        )

    golden = golden[
        ~golden["golden_customer_id"].isin([a, b])
    ].copy()

    golden = pd.concat(
        [golden, pd.DataFrame([merged_g])],
        ignore_index=True
    )

    customer_360 = customer_360[
        ~customer_360["golden_customer_id"].isin([a, b])
    ].copy()

    customer_360 = pd.concat(
        [customer_360, pd.DataFrame([merged_c])],
        ignore_index=True
    )


# ---------------- EXISTING APIS ----------------

@app.get("/")
def home():
    return {
        "message": "CDP Backend Running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/customers")
def get_customers():
    return records(customer_360.head(100))


@app.get("/customers/search/{name}")
def search_customer(name: str):

    result = customer_360[
        customer_360["full_name"].astype(str).str.contains(
            name,
            case=False,
            na=False
        )
    ]

    return records(result.head(50))


@app.get("/customers/{customer_id}")
def get_customer(customer_id: str):

    result = customer_360[
        customer_360["golden_customer_id"] == customer_id
    ]

    if result.empty:
        raise HTTPException(404, "Customer not found")

    return records(result)


@app.get("/segments")
def get_segments():
    return customer_360["segment"].value_counts().to_dict()


@app.get("/segments/{segment_name}")
def get_segment(segment_name: str):

    result = customer_360[
        customer_360["segment"].astype(str).str.upper()
        == segment_name.upper()
    ]

    return records(result)


@app.get("/reviews/pending")
def pending_reviews():

    result = review_queue[
        review_queue["review_status"] == "PENDING"
    ]

    return records(result)


# ---------------- NEW CUSTOMER INGESTION API ----------------

@app.post("/customers/ingest")
def ingest_customer(data: NewCustomer):

    global golden, customer_360, review_queue

    source_system = data.source_system.strip().upper()

    if source_system not in {
        "POS",
        "ECOM",
        "AGGREGATOR"
    }:

        raise HTTPException(
            400,
            "Source must be POS, ECOM or AGGREGATOR"
        )

    clean = {
        "clean_name": clean_text(data.full_name),
        "clean_phone": clean_phone(data.phone),
        "clean_email": clean_email(data.email),
        "clean_address": clean_text(data.address),
        "clean_pincode": re.sub(
            r"\D",
            "",
            str(data.pincode or "")
        ),
    }

    if not clean["clean_name"]:
        raise HTTPException(
            400,
            "Customer name is required"
        )

    source_id = next_id(
        golden["source_record_ids"].fillna("").astype(str),
        "SRC"
    )

    gcr_id = next_id(
        golden["golden_customer_id"],
        "GCR"
    )

    created_at = pd.Timestamp.utcnow().isoformat()

    # Compare the new customer against existing Golden Records.
    candidates = []

    new_match_record = {**clean}

    for _, existing in golden.iterrows():

        scores = score_candidate(
            new_match_record,
            existing
        )

        has_strong_identifier = (
            scores["phone_score"] == 100
            or scores["email_score"] == 100
        )

        if (
            scores["overall_score"] >= 60
            and has_strong_identifier
        ):

            candidates.append(
                (scores["overall_score"], existing, scores)
            )

    best = sorted(
        candidates,
        key=lambda x: x[0],
        reverse=True
    )

    source_row = {
        "source_record_id": source_id,
        "source_system": source_system,
        "source_customer_ref": f"{source_system}-{source_id}",
        "full_name_raw": data.full_name,
        "phone_raw": data.phone,
        "email_raw": data.email,
        "address_raw": data.address,
        "pincode_raw": data.pincode,
        "outlet_id": data.outlet_id,
        "created_at": created_at,
        "marketing_opt_in": data.marketing_opt_in,
        "golden_customer_id": gcr_id,
        **clean,
    }

    golden_row = {
        "golden_customer_id": gcr_id,
        "full_name": clean["clean_name"],
        "phone": clean["clean_phone"] or None,
        "email": clean["clean_email"] or None,
        "address": clean["clean_address"] or None,
        "pincode": clean["clean_pincode"] or None,
        "primary_source_record_id": source_id,
        "source_record_count": 1,
        "source_systems": source_system,
        "source_record_ids": source_id,
        "needs_review": bool(best),
    }

    golden = pd.concat(
        [golden, pd.DataFrame([golden_row])],
        ignore_index=True
    )

    customer_360 = pd.concat(
        [
            customer_360,
            pd.DataFrame([
                make_customer360_row(golden_row)
            ])
        ],
        ignore_index=True
    )

    review_created = False
    best_match = None

    if best:

        score, existing, scores = best[0]

        existing_id = existing["golden_customer_id"]

        queue_row = {
            "source_record_id_a": str(
                existing.get("primary_source_record_id")
            ),
            "source_record_id_b": source_id,
            **scores,
            "decision": "REVIEW",
            "review_status": "PENDING",
            "reviewed_by": None,
            "review_note": None,
            "reviewed_at": None,
            "golden_customer_id_a": existing_id,
            "golden_customer_id_b": gcr_id,
            "merge_required": True,
        }

        review_queue = pd.concat(
            [
                review_queue,
                pd.DataFrame([queue_row])
            ],
            ignore_index=True
        )

        review_created = True

        best_match = {
            "golden_customer_id": existing_id,
            "full_name": existing.get("full_name"),
            **scores,
            "decision": "REVIEW",
        }

    save_data()
    append_source_row(source_row)

    return {
        "message": "Customer record received and cleaned",
        "source_record_id": source_id,
        "new_golden_customer_id": gcr_id,
        "cleaned": clean,
        "review_created": review_created,
        "best_match": best_match,
        "next_step": (
            "Open Duplicate Review to approve or reject the possible match."
            if review_created
            else "No likely duplicate found; new customer profile created."
        ),
    }


# ---------------- REVIEW AND APPROVAL ----------------

def perform_review(
    idx,
    decision,
    reviewer,
    reason
):

    global review_queue, golden, customer_360

    if idx not in review_queue.index:
        raise HTTPException(404, "Review not found")

    if (
        str(review_queue.loc[idx, "review_status"]).upper()
        != "PENDING"
    ):

        raise HTTPException(
            400,
            "Already reviewed"
        )

    if decision == "APPROVED":

        a = review_queue.loc[
            idx,
            "golden_customer_id_a"
        ]

        b = review_queue.loc[
            idx,
            "golden_customer_id_b"
        ]

        if pd.isna(a) or pd.isna(b) or a == b:
            raise HTTPException(
                400,
                "Invalid merge candidates"
            )

        merge_golden_records(a, b)

    elif decision != "REJECTED":

        raise HTTPException(
            400,
            "Invalid decision"
        )

    review_queue.loc[
        idx,
        "review_status"
    ] = decision

    if "reviewer" in review_queue.columns:
        review_queue.loc[idx, "reviewer"] = reviewer

    if "reviewed_by" in review_queue.columns:
        review_queue.loc[idx, "reviewed_by"] = reviewer

    if "review_reason" in review_queue.columns:
        review_queue.loc[idx, "review_reason"] = reason

    if "review_note" in review_queue.columns:
        review_queue.loc[idx, "review_note"] = reason

    if "reviewed_at" in review_queue.columns:
        review_queue.loc[
            idx,
            "reviewed_at"
        ] = pd.Timestamp.utcnow().isoformat()

    save_data()

    return {
        "message": "Review saved",
        "decision": decision,
        "golden_customers": len(golden),
        "customer_profiles": len(customer_360),
    }


@app.post("/reviews/decision")
def review_decision(data: ReviewDecision):

    raise HTTPException(
        400,
        "Use /reviews/approve or /reviews/reject"
    )


@app.post("/reviews/approve")
def approve(data: ReviewDecision):

    return perform_review(
        data.match_index,
        "APPROVED",
        data.reviewer,
        data.reason
    )


@app.post("/reviews/reject")
def reject(data: ReviewDecision):

    return perform_review(
        data.match_index,
        "REJECTED",
        data.reviewer,
        data.reason
    )
