import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import triage  # noqa: E402
from triage import LLMError, triage_ticket  # noqa: E402

GOOD = {
    "category": "Billing",
    "priority": "P2",
    "sentiment": "Frustrated",
    "team": "Payments Team",
    "reply": "Hi, I'm sorry about the double charge. I've flagged it for our Payments Team.",
}


class FakeLLM:
    """Returns scripted outputs in order; Exceptions in the script are raised."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(self, system, messages):
        self.calls.append([dict(m) for m in messages])
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)


class RetryAndValidation(unittest.TestCase):
    def run_triage(self, llm):
        return triage_ticket("Charged twice", "I was charged twice", llm=llm, backoff=0)

    def test_valid_first_try(self):
        out = self.run_triage(FakeLLM(GOOD))
        self.assertEqual(out["engine"], "llm")
        self.assertEqual(out["attempts"], 1)
        self.assertEqual(out["result"].category, "Billing")

    def test_malformed_json_is_retried_with_feedback(self):
        llm = FakeLLM("Sure! Here is the JSON: {oops", GOOD)
        out = self.run_triage(llm)
        self.assertEqual(out["engine"], "llm")
        self.assertEqual(out["attempts"], 2)
        feedback = llm.calls[1][-1]["content"]
        self.assertIn("invalid", feedback)
        self.assertEqual(llm.calls[1][-2]["role"], "assistant")

    def test_bad_enum_value_is_retried(self):
        llm = FakeLLM({**GOOD, "priority": "P9"}, GOOD)
        out = self.run_triage(llm)
        self.assertEqual(out["attempts"], 2)

    def test_extra_and_missing_keys_rejected(self):
        with self.assertRaises(ValueError):
            triage.parse_model_output(json.dumps({**GOOD, "confidence": 0.9}))
        missing = {k: v for k, v in GOOD.items() if k != "reply"}
        with self.assertRaises(ValueError):
            triage.parse_model_output(json.dumps(missing))

    def test_team_must_match_category(self):
        with self.assertRaises(ValueError):
            triage.parse_model_output(json.dumps({**GOOD, "team": "Logistics Team"}))

    def test_code_fence_and_case_are_tolerated(self):
        raw = "```json\n" + json.dumps({**GOOD, "priority": "p2", "category": "billing"}) + "\n```"
        self.assertEqual(triage.parse_model_output(raw).priority, "P2")

    def test_gives_up_and_falls_back_to_offline_engine(self):
        out = self.run_triage(FakeLLM("nope", "still nope", "[]"))
        self.assertEqual(out["engine"], "offline-fallback")
        self.assertIn("no valid output", out["note"])
        self.assertEqual(out["result"].category, "Billing")

    def test_network_errors_fall_back(self):
        out = self.run_triage(FakeLLM(LLMError("boom"), LLMError("boom"), LLMError("boom")))
        self.assertEqual(out["engine"], "offline-fallback")

    def test_network_error_then_success(self):
        out = self.run_triage(FakeLLM(LLMError("blip"), GOOD))
        self.assertEqual(out["engine"], "llm")
        self.assertEqual(out["attempts"], 2)

    def test_offline_engine_without_client(self):
        out = triage_ticket(None, "My account was hacked and someone changed my password!", llm=None)
        self.assertEqual(out["engine"], "offline")
        self.assertEqual(out["result"].category, "Account")
        self.assertEqual(out["result"].priority, "P1")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["TRIAGE_DB"] = os.path.join(self.tmp.name, "t.db")
        import app as app_module

        self.app_module = app_module
        self.client = app_module.create_app(llm=None).test_client()

    def tearDown(self):
        os.environ.pop("TRIAGE_DB", None)
        self.tmp.cleanup()

    def post_text(self, text):
        return self.client.post("/api/triage", json={"text": text})

    def test_single_ticket_roundtrip(self):
        res = self.post_text("Hi, I was charged twice for my March subscription. Please refund one payment today, this is urgent. Order #10482")
        self.assertEqual(res.status_code, 201)
        t = res.get_json()["tickets"][0]
        self.assertEqual((t["category"], t["priority"], t["team"]), ("Billing", "P2", "Payments Team"))
        self.assertEqual(t["display_id"], "#10482")
        listing = self.client.get("/api/tickets").get_json()["tickets"]
        self.assertEqual(len(listing), 1)

    def test_validation_errors(self):
        self.assertEqual(self.post_text("   ").status_code, 400)
        self.assertEqual(self.post_text("x" * 5001).status_code, 400)
        self.assertEqual(self.client.post("/api/triage", data="not json").status_code, 400)

    def test_csv_upload_filters_and_stats(self):
        csv_bytes = b"id,subject,body\nA1,Late,My order is late and cold\nA2,Pw,I forgot my password\n"
        res = self.client.post("/api/triage/csv", data={"file": (io.BytesIO(csv_bytes), "t.csv")},
                               content_type="multipart/form-data")
        self.assertEqual(res.status_code, 201)
        self.assertEqual(len(res.get_json()["tickets"]), 2)
        only_account = self.client.get("/api/tickets?category=Account").get_json()["tickets"]
        self.assertEqual([t["ref"] for t in only_account], ["A2"])
        stats = self.client.get("/api/stats").get_json()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(sum(stats["by_category"]), 2)
        filtered = self.client.get("/api/stats?category=Delivery").get_json()
        self.assertEqual(filtered["total"], 1)

    def test_bad_csv(self):
        res = self.client.post("/api/triage/csv", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "t.csv")},
                               content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

    def test_sample_edit_and_clear(self):
        res = self.client.post("/api/triage/sample")
        self.assertEqual(res.status_code, 201)
        tickets = res.get_json()["tickets"]
        self.assertGreaterEqual(len(tickets), 30)
        tid = tickets[0]["id"]
        edited = self.client.patch(f"/api/tickets/{tid}", json={"reply": "A brand new reply for the customer."})
        self.assertEqual(edited.get_json()["ticket"]["reply"], "A brand new reply for the customer.")
        self.assertEqual(self.client.patch("/api/tickets/99999", json={"reply": "hello there"}).status_code, 404)
        self.assertEqual(self.client.delete("/api/tickets").get_json()["deleted"], len(tickets))

    def test_meta_reports_engine(self):
        self.assertEqual(self.client.get("/api/meta").get_json()["engine"], "offline")


if __name__ == "__main__":
    unittest.main()
