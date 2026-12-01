
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import numpy as np

app = FastAPI(title="CDP Customer Data Platform")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).resolve().parent
OUTPUT = BASE

GOLDEN_FILE = OUTPUT / "golden_customer_records.csv"
CUSTOMER_FILE = OUTPUT / "customer_360_segmented.csv"
REVIEW_FILE = OUTPUT / "duplicate_review_queue.csv"

golden = pd.read_csv(GOLDEN_FILE)
customer_360 = pd.read_csv(CUSTOMER_FILE)
review_queue = pd.read_csv(REVIEW_FILE)

class ReviewDecision(BaseModel):
    match_index: int
    reviewer: str
    reason: str


def records(df):
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def save_data():
    golden.to_csv(GOLDEN_FILE, index=False)
    customer_360.to_csv(CUSTOMER_FILE, index=False)
    review_queue.to_csv(REVIEW_FILE, index=False)


@app.get("/")
def home():
    return {"message": "CDP Backend Running", "status": "success"}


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
            name, case=False, na=False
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


@app.post("/reviews/decision")
def review_decision(data: ReviewDecision):

    global golden, customer_360, review_queue

    idx = data.match_index

    if idx not in review_queue.index:
        raise HTTPException(404, "Review not found")

    if review_queue.loc[idx, "review_status"] != "PENDING":
        raise HTTPException(400, "Already reviewed")

    decision = review_queue.loc[idx, "review_status"]

    # Use APPROVED or REJECTED through the reason field:
    # This endpoint is intentionally replaced below by a separate action.

    raise HTTPException(
        400,
        "Use /reviews/approve or /reviews/reject"
    )


def perform_review(idx, decision, reviewer, reason):

    global golden, customer_360, review_queue

    if idx not in review_queue.index:
        raise HTTPException(404, "Review not found")

    if review_queue.loc[idx, "review_status"] != "PENDING":
        raise HTTPException(400, "Already reviewed")

    if decision == "APPROVED":

        a = review_queue.loc[idx, "golden_customer_id_a"]
        b = review_queue.loc[idx, "golden_customer_id_b"]

        if pd.isna(a) or pd.isna(b) or a == b:
            raise HTTPException(400, "Invalid merge candidates")

        row_a = golden[golden["golden_customer_id"] == a]
        row_b = golden[golden["golden_customer_id"] == b]

        if row_a.empty or row_b.empty:
            raise HTTPException(404, "Golden record not found")

        merged = row_a.iloc[0].copy()

        ids = (
            str(merged["source_record_ids"]).split(", ")
            + str(row_b.iloc[0]["source_record_ids"]).split(", ")
        )

        merged["source_record_ids"] = ", ".join(dict.fromkeys(ids))
        merged["source_record_count"] = len(set(ids))

        systems = (
            str(merged["source_systems"]).split(", ")
            + str(row_b.iloc[0]["source_systems"]).split(", ")
        )
        merged["source_systems"] = ", ".join(sorted(set(systems)))

        new_golden = golden[
            ~golden["golden_customer_id"].isin([a, b])
        ].copy()

        new_golden = pd.concat(
            [new_golden, pd.DataFrame([merged])],
            ignore_index=True
        )

        new_360 = customer_360[
            customer_360["golden_customer_id"] != b
        ].copy()

        golden = new_golden
        customer_360 = new_360

    elif decision != "REJECTED":
        raise HTTPException(400, "Invalid decision")

    review_queue.loc[idx, "review_status"] = decision
    review_queue.loc[idx, "reviewer"] = reviewer
    review_queue.loc[idx, "review_reason"] = reason

    save_data()

    return {
        "message": "Review saved",
        "decision": decision,
        "golden_customers": len(golden),
        "customer_profiles": len(customer_360)
    }


@app.post("/reviews/approve")
def approve(data: ReviewDecision):
    return perform_review(
        data.match_index, "APPROVED", data.reviewer, data.reason
    )


@app.post("/reviews/reject")
def reject(data: ReviewDecision):
    return perform_review(
        data.match_index, "REJECTED", data.reviewer, data.reason
    )
