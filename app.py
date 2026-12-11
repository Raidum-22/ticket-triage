"""Flask API + static frontend for the ticket triage assistant.

Run:  python app.py          (dev)
      gunicorn "app:create_app()"   (production)
"""
from __future__ import annotations

import csv
import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, request, send_from_directory

import db
from triage import (
    CATEGORIES,
    MAX_CHARS,
    PRIORITIES,
    PRIORITY_LABEL,
    SENTIMENTS,
    TEAMS,
    build_client_from_env,
    extract_ref,
    triage_ticket,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_BATCH = 100
MAX_WORKERS = 5
_ENV = object()  # sentinel: "build the LLM client from environment variables"

_BODY_KEYS = ("body", "text", "message", "description", "ticket", "content")
_SUBJECT_KEYS = ("subject", "title")
_ID_KEYS = ("id", "ticket_id", "ref")


def _pick(row: dict, keys) -> str:
    for k in keys:
        if row.get(k) not in (None, ""):
            return str(row[k]).strip()
    return ""


def parse_csv(data: bytes) -> list[dict]:
    """Parse an uploaded CSV into [{ref, subject, body}] (header names are case-insensitive)."""
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("The CSV is empty.")
    items = []
    for raw in reader:
        row = {(k or "").strip().lower(): v for k, v in raw.items()}
        body = _pick(row, _BODY_KEYS)
        if not body:
            continue
        items.append({"ref": _pick(row, _ID_KEYS) or None, "subject": _pick(row, _SUBJECT_KEYS) or None, "body": body})
    if not items:
        raise ValueError("No tickets found. The CSV needs a header row with a 'body' column (optionally 'id' and 'subject').")
    return items


def create_app(llm=_ENV) -> Flask:
    app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024  # 1 MB uploads
    client = build_client_from_env() if llm is _ENV else llm
    db.init_db()

    def fail(message: str, status: int = 400):
        return jsonify({"error": message}), status

    def run_triage(items: list[dict]) -> list[dict]:
        def work(item):
            return triage_ticket(item["subject"], item["body"], llm=client)

        if client is not None and len(items) > 1:
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                outcomes = list(pool.map(work, items))
        else:
            outcomes = [work(i) for i in items]

        saved = []
        conn = db.connect()
        try:
            for item, out in zip(items, outcomes):
                new_id = db.insert_ticket(
                    conn,
                    ref=item["ref"] or extract_ref(item["body"]),
                    subject=item["subject"],
                    body=item["body"],
                    result=out["result"],
                    engine=out["engine"],
                    attempts=out["attempts"],
                )
                saved.append(new_id)
            conn.commit()
        finally:
            conn.close()
        return [db.get_ticket(i) for i in saved]

    def clip(items: list[dict]) -> list[str]:
        warnings = []
        for n, item in enumerate(items, 1):
            if len(item["body"]) > MAX_CHARS:
                item["body"] = item["body"][:MAX_CHARS]
                warnings.append(f"Ticket {n} was longer than {MAX_CHARS:,} characters and was truncated.")
        return warnings

    # ---- pages & metadata -------------------------------------------------
    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/meta")
    def meta():
        return jsonify(
            categories=CATEGORIES,
            priorities=PRIORITIES,
            priority_labels=PRIORITY_LABEL,
            sentiments=SENTIMENTS,
            teams=TEAMS,
            max_chars=MAX_CHARS,
            max_batch=MAX_BATCH,
            engine="llm" if client is not None else "offline",
            model=getattr(client, "model", None),
        )

    # ---- triage -----------------------------------------------------------
    @app.post("/api/triage")
    def triage_endpoint():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return fail("Send a JSON body like {\"text\": \"...\"}.")
        if "tickets" in payload:
            raw = payload["tickets"]
            if not isinstance(raw, list) or not raw:
                return fail("'tickets' must be a non-empty list.")
            if len(raw) > MAX_BATCH:
                return fail(f"At most {MAX_BATCH} tickets per request.")
            items = []
            for n, r in enumerate(raw, 1):
                body = str((r or {}).get("body", "")).strip() if isinstance(r, dict) else ""
                if not body:
                    return fail(f"Ticket {n} has no 'body'.")
                items.append({
                    "ref": (str(r["id"]).strip() if r.get("id") else None),
                    "subject": (str(r["subject"]).strip() if r.get("subject") else None),
                    "body": body,
                })
        else:
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                return fail("Please paste some ticket text first.")
            if len(text) > MAX_CHARS:
                return fail(f"Ticket text is capped at {MAX_CHARS:,} characters.")
            subject = payload.get("subject")
            items = [{"ref": None, "subject": subject.strip() if isinstance(subject, str) and subject.strip() else None,
                      "body": text.strip()}]
        warnings = clip(items)
        return jsonify(tickets=run_triage(items), warnings=warnings), 201

    @app.post("/api/triage/csv")
    def triage_csv():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return fail("Attach a CSV file in the 'file' field.")
        try:
            items = parse_csv(upload.read())
        except ValueError as exc:
            return fail(str(exc))
        warnings = []
        if len(items) > MAX_BATCH:
            warnings.append(f"Only the first {MAX_BATCH} of {len(items)} tickets were processed.")
            items = items[:MAX_BATCH]
        warnings += clip(items)
        return jsonify(tickets=run_triage(items), warnings=warnings), 201

    @app.post("/api/triage/sample")
    def triage_sample():
        path = os.path.join(BASE_DIR, "data", "sample_tickets.csv")
        with open(path, "rb") as fh:
            items = parse_csv(fh.read())
        return jsonify(tickets=run_triage(items), warnings=[]), 201

    # ---- reading & editing ------------------------------------------------
    @app.get("/api/tickets")
    def tickets():
        return jsonify(tickets=db.list_tickets({k: request.args.get(k, "") for k in (*db.FILTER_COLUMNS, "q")}))

    @app.get("/api/stats")
    def stats():
        return jsonify(db.stats({k: request.args.get(k, "") for k in (*db.FILTER_COLUMNS, "q")}))

    @app.patch("/api/tickets/<int:ticket_id>")
    def edit_ticket(ticket_id: int):
        payload = request.get_json(silent=True) or {}
        reply = payload.get("reply")
        if not isinstance(reply, str) or not reply.strip():
            return fail("'reply' must be a non-empty string.")
        if len(reply) > 1200:
            return fail("Replies are capped at 1,200 characters.")
        if not db.update_reply(ticket_id, reply.strip()):
            return fail("Ticket not found.", 404)
        return jsonify(ticket=db.get_ticket(ticket_id))

    @app.delete("/api/tickets")
    def clear():
        return jsonify(deleted=db.clear_all())

    @app.errorhandler(413)
    def too_large(_):
        return fail("That file is too large (1 MB max).", 413)

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=bool(os.environ.get("DEBUG")))
