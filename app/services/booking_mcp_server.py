"""Mock booking MCP server for the Travel Support multi-agent system.

Exposes a small airline/hotel booking backend as MCP tools so LangGraph agents
can look up bookings and, after human approval, cancel, refund or change them.

Storage is SQLite, so bookings, changes and the audit trail survive restarts.
Every write tool:
  * verifies the customer (booking reference + last name),
  * requires an approval_id from the human-in-the-loop step,
  * is idempotent on approval_id (replaying the same approval does nothing new),
  * writes an audit_log row.

Run standalone (stdio transport):
    python -m app.services.booking_mcp_server

Inspect it with the MCP Inspector:
    npx @modelcontextprotocol/inspector python -m app.services.booking_mcp_server
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("BOOKING_DB_PATH", ROOT / "data" / "bookings.db"))

mcp = FastMCP("travel-booking")

# Fare rules: cancellation fee as a share of the fare, by days before departure.
FARE_RULES = {
    "flexible": [(0, 0.0)],
    "standard": [(14, 0.10), (3, 0.25), (0, 0.50)],
    "saver": [(30, 0.50), (0, 1.00)],
}
DATE_CHANGE_FEE = {"flexible": 0, "standard": 1500, "saver": 3000}

SEED_BOOKINGS = [
    ("TRV1001", "Sharma", "flight", "AI 101 DEL-BOM", "2027-01-20", 6500, "standard"),
    ("TRV1002", "Verma", "flight", "6E 2045 BLR-GOI", "2027-02-02", 4200, "saver"),
    ("TRV1003", "Iyer", "hotel", "Taj Lake Palace, Udaipur (2 nights)", "2027-01-10", 38000, "flexible"),
    ("TRV1004", "Khan", "flight", "UK 955 DEL-DXB", "2027-03-15", 18500, "standard"),
    ("TRV1005", "Das", "hotel", "Mountain View Resort, Manali (3 nights)", "2026-12-28", 12600, "saver"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS bookings (
                ref TEXT PRIMARY KEY,
                last_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                item TEXT NOT NULL,
                travel_date TEXT NOT NULL,
                amount_inr INTEGER NOT NULL,
                fare_class TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'confirmed',
                refund_inr INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                approval_id TEXT PRIMARY KEY,
                ref TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL,
                result TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        if conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0:
            conn.executemany(
                "INSERT INTO bookings (ref, last_name, kind, item, travel_date, amount_inr, fare_class, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [row + (_now(),) for row in SEED_BOOKINGS],
            )


def _verified(conn: sqlite3.Connection, ref: str, last_name: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM bookings WHERE ref = ?", (ref.strip().upper(),)).fetchone()
    if row is None or row["last_name"].lower() != last_name.strip().lower():
        # Same message for both cases so the tool can't be used to probe references.
        raise ValueError("No booking matches that reference and last name.")
    return row


def _public(row: sqlite3.Row) -> dict:
    return {k: row[k] for k in ("ref", "kind", "item", "travel_date", "amount_inr", "fare_class", "status", "refund_inr")}


def _quote(row: sqlite3.Row, today: date | None = None) -> dict:
    today = today or date.today()
    days_left = (date.fromisoformat(row["travel_date"]) - today).days
    if row["status"] != "confirmed":
        return {"eligible": False, "reason": f"Booking is already {row['status']}."}
    if days_left < 0:
        return {"eligible": False, "reason": "Travel date has passed."}
    fee_share = next(share for min_days, share in FARE_RULES[row["fare_class"]] if days_left >= min_days)
    refund = round(row["amount_inr"] * (1 - fee_share))
    return {
        "eligible": refund > 0,
        "days_before_travel": days_left,
        "fare_class": row["fare_class"],
        "cancellation_fee_inr": row["amount_inr"] - refund,
        "refund_inr": refund,
        "reason": "Fare rules allow a refund." if refund > 0 else "Fare is non-refundable this close to travel.",
    }


def _replayed(conn: sqlite3.Connection, approval_id: str) -> dict | None:
    if not approval_id or len(approval_id) < 8:
        raise ValueError("A valid approval_id from the human approval step is required.")
    row = conn.execute("SELECT result FROM audit_log WHERE approval_id = ?", (approval_id,)).fetchone()
    return {**json.loads(row["result"]), "replayed": True} if row else None


def _audit(conn: sqlite3.Connection, approval_id: str, ref: str, action: str, detail: dict, result: dict) -> dict:
    conn.execute(
        "INSERT INTO audit_log (approval_id, ref, action, detail, result, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (approval_id, ref, action, json.dumps(detail), json.dumps(result), _now()),
    )
    return result


# ---------------------------------------------------------------- read tools


@mcp.tool()
def get_booking(booking_ref: str, last_name: str) -> dict:
    """Look up a booking. Requires the booking reference and the passenger's last name."""
    with _db() as conn:
        return _public(_verified(conn, booking_ref, last_name))


@mcp.tool()
def check_refund_eligibility(booking_ref: str, last_name: str) -> dict:
    """Quote the cancellation fee and refund for a booking under its fare rules. Changes nothing."""
    with _db() as conn:
        row = _verified(conn, booking_ref, last_name)
        return {"ref": row["ref"], **_quote(row)}


def _validate_change(row: sqlite3.Row, new_date: str) -> date:
    if row["status"] != "confirmed":
        raise ValueError(f"Booking is already {row['status']}.")
    try:
        target = date.fromisoformat(new_date)
    except ValueError:
        raise ValueError("new_date must be in YYYY-MM-DD format.") from None
    if target <= date.today():
        raise ValueError("New date must be in the future.")
    if target.isoformat() == row["travel_date"]:
        raise ValueError("The booking is already on that date.")
    return target


@mcp.tool()
def quote_date_change(booking_ref: str, last_name: str, new_date: str) -> dict:
    """Check whether a booking can move to new_date (YYYY-MM-DD) and quote the change fee. Changes nothing."""
    with _db() as conn:
        row = _verified(conn, booking_ref, last_name)
        target = _validate_change(row, new_date)
        return {"ref": row["ref"], "old_date": row["travel_date"], "new_date": target.isoformat(),
                "fare_class": row["fare_class"], "change_fee_inr": DATE_CHANGE_FEE[row["fare_class"]]}


# --------------------------------------------- write tools (approval required)


@mcp.tool()
def cancel_booking(booking_ref: str, last_name: str, approval_id: str) -> dict:
    """Cancel a booking and issue the refund its fare rules allow.

    Only call after a human has approved the cancellation; pass that approval's id.
    """
    with _db() as conn:
        if (prior := _replayed(conn, approval_id)) is not None:
            return prior
        row = _verified(conn, booking_ref, last_name)
        quote = _quote(row)
        if row["status"] != "confirmed" or quote.get("days_before_travel", -1) < 0:
            raise ValueError(quote["reason"])
        conn.execute(
            "UPDATE bookings SET status = 'cancelled', refund_inr = ?, updated_at = ? WHERE ref = ?",
            (quote["refund_inr"], _now(), row["ref"]),
        )
        result = {"ref": row["ref"], "status": "cancelled", "refund_inr": quote["refund_inr"],
                  "cancellation_fee_inr": quote["cancellation_fee_inr"]}
        return _audit(conn, approval_id, row["ref"], "cancel", {}, result)


@mcp.tool()
def change_travel_date(booking_ref: str, last_name: str, new_date: str, approval_id: str) -> dict:
    """Move a confirmed booking to a new date (YYYY-MM-DD), charging the fare class's change fee.

    Only call after a human has approved the change; pass that approval's id.
    """
    with _db() as conn:
        if (prior := _replayed(conn, approval_id)) is not None:
            return prior
        row = _verified(conn, booking_ref, last_name)
        target = _validate_change(row, new_date)
        fee =DATE_CHANGE_FEE[row["fare_class"]]
        conn.execute(
            "UPDATE bookings SET travel_date = ?, amount_inr = amount_inr + ?, updated_at = ? WHERE ref = ?",
            (target.isoformat(), fee, _now(), row["ref"]),
        )
        result = {"ref": row["ref"], "status": "confirmed", "old_date": row["travel_date"],
                  "new_date": target.isoformat(), "change_fee_inr": fee}
        return _audit(conn, approval_id, row["ref"], "change_date", {"new_date": new_date}, result)


@mcp.tool()
def get_audit_log(booking_ref: str, last_name: str) -> list[dict]:
    """Show every approved action taken on a booking, oldest first."""
    with _db() as conn:
        row = _verified(conn, booking_ref, last_name)
        rows = conn.execute(
            "SELECT action, detail, result, created_at FROM audit_log WHERE ref = ? ORDER BY created_at",
            (row["ref"],),
        ).fetchall()
        return [{"action": r["action"], "detail": json.loads(r["detail"]),
                 "result": json.loads(r["result"]), "at": r["created_at"]} for r in rows]


init_db()

if __name__ == "__main__":
    mcp.run()
