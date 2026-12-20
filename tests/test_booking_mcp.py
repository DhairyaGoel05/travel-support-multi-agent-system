"""The booking MCP server, exercised over a real stdio MCP connection."""
import pytest

from app.services import booking_tools
from app.services.booking_tools import BookingToolError


def test_lookup_is_case_insensitive():
    b = booking_tools.call("get_booking", booking_ref="trv1001", last_name="SHARMA")
    assert b["ref"] == "TRV1001" and b["status"] == "confirmed"


def test_wrong_last_name_is_rejected_without_leaking_existence():
    with pytest.raises(BookingToolError, match="No booking matches"):
        booking_tools.call("get_booking", booking_ref="TRV1001", last_name="Nobody")


def test_refund_quote_follows_fare_rules():
    q = booking_tools.call("check_refund_eligibility", booking_ref="TRV1003", last_name="Iyer")
    assert q["fare_class"] == "flexible" and q["cancellation_fee_inr"] == 0 and q["refund_inr"] == 38000


def test_cancel_requires_approval_id():
    with pytest.raises(BookingToolError, match="approval_id"):
        booking_tools.call("cancel_booking", booking_ref="TRV1001", last_name="Sharma", approval_id="")


def test_cancel_is_idempotent_and_audited():
    first = booking_tools.call("cancel_booking", booking_ref="TRV1001", last_name="Sharma", approval_id="appr-0001")
    again = booking_tools.call("cancel_booking", booking_ref="TRV1001", last_name="Sharma", approval_id="appr-0001")
    assert first["status"] == "cancelled" and again["replayed"] is True
    assert again["refund_inr"] == first["refund_inr"]
    with pytest.raises(BookingToolError, match="already cancelled"):
        booking_tools.call("cancel_booking", booking_ref="TRV1001", last_name="Sharma", approval_id="appr-0002")
    log = booking_tools.call("get_audit_log", booking_ref="TRV1001", last_name="Sharma")
    log = log if isinstance(log, list) else [log]
    assert [entry["action"] for entry in log] == ["cancel"]


def test_date_change_quote_then_change():
    q = booking_tools.call("quote_date_change", booking_ref="TRV1004", last_name="Khan", new_date="2027-04-01")
    assert q["change_fee_inr"] == 1500
    r = booking_tools.call("change_travel_date", booking_ref="TRV1004", last_name="Khan",
                           new_date="2027-04-01", approval_id="appr-0003")
    assert r["old_date"] == "2027-03-15" and r["new_date"] == "2027-04-01"
    assert booking_tools.call("get_booking", booking_ref="TRV1004", last_name="Khan")["travel_date"] == "2027-04-01"


@pytest.mark.parametrize("bad", ["01-04-2027", "2020-01-01"])
def test_date_change_rejects_bad_dates(bad):
    with pytest.raises(BookingToolError):
        booking_tools.call("quote_date_change", booking_ref="TRV1004", last_name="Khan", new_date=bad)
