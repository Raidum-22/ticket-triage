# Ticket Triage & Evaluation System

An automated customer support ticket triage pipeline and web dashboard that classifies incoming tickets across **Category**, **Priority**, **Sentiment**, and **Assigned Team**, paired with an evaluation harness to benchmark accuracy against labeled ground-truth data.

---

## Features

- **Dual-Engine Classification (`triage.py`):**
  - **Offline Rule-Based Engine:** Deterministic keyword, pattern, and heuristic scoring for zero-latency, zero-cost triage.
  - **LLM Engine:** Structured classification for nuanced, edge-case, or multi-intent tickets.
- **Interactive Web Dashboard (`app.py`, `static/`):**
  - Single-ticket triage form and bulk CSV upload.
  - Persistent SQLite storage (`db.py`) with filtering, status tracking, and CSV export (`triaged_tickets.csv`).
- **Automated Evaluation Suite (`evaluate.py`):**
  - Benchmarks predictions against `data/labeled_tickets.csv` across all four target fields and outputs `results/eval_report.json` and `results/eval_report.md`.

---

## Project Structure

```text
ticket-triage/
├── app.py                  # Flask/FastAPI web server and API endpoints
├── db.py                   # SQLite database initialization and queries
├── triage.py               # Offline heuristic & LLM triage engines
├── evaluate.py             # Evaluation script comparing predictions vs. gold labels
├── requirements.txt        # Python dependencies
├── Procfile                # Deployment entrypoint
├── data/
│   ├── labeled_tickets.csv # 20-ticket gold-standard evaluation dataset (L01–L20)
│   └── sample_tickets.csv  # Sample unlabeled batch for testing
├── results/
│   ├── eval_report.json    # Detailed machine-readable evaluation output
│   └── eval_report.md      # Human-readable accuracy summary and miss log
├── static/
│   ├── index.html          # Dashboard UI
│   ├── style.css           # Styling
│   └── app.js              # Frontend logic
└── tests/
    └── test_triage.py      # Unit tests for triage rules and edge cases
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web Application

```bash
python app.py
```

Open your browser to the local server URL printed in the terminal to triage individual tickets or upload a CSV batch.

### 3. Run Evaluation

```bash
# Run offline rule-based evaluation
python evaluate.py --file data/labeled_tickets.csv --engine offline

# Run LLM-based evaluation (requires API key configured in environment)
python evaluate.py --file data/labeled_tickets.csv --engine llm
```

---

## Latest Evaluation Results (`data/labeled_tickets.csv`, $N = 20$)

Evaluated across the updated 20-ticket dataset (`L01`–`L20`) sourced from `triaged_tickets.csv`:

### Accuracy Summary

| Metric | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| **Category** | 19 / 20 | **95.0%** |
| **Team** | 19 / 20 | **95.0%** |
| **Priority** | 18 / 20 | **90.0%** |
| **Sentiment** | 14 / 20 | **70.0%** |
| **Exact Match (All 4 Fields)** | 12 / 20 | **60.0%** |

### Recorded Misses (8 Tickets)

| Ticket ID | Field(s) Missed | Gold Label | Predicted | Notes / Pattern |
| :--- | :--- | :--- | :--- | :--- |
| **L03** | `sentiment` | `Neutral` | `Concerned` | Feature/checkout inquiry ("EMI option missing") interpreted as user concern |
| **L04** | `sentiment` | `Frustrated` | `Concerned` | High-urgency fraud report ("Someone used my wallet") under-scored on frustration |
| **L05** | `category`, `team` | `Delivery` / `Logistics Team` | `Other` / `General Support` | Pre-order serviceability/pincode check ("Do you deliver to my area?") missed delivery keywords |
| **L07** | `sentiment` | `Concerned` | `Neutral` | Missing 15% invoice discount read as purely informational |
| **L13** | `priority`, `sentiment` | `P2` / `Frustrated` | `P3` / `Neutral` | Duplicate charge ("Paid twice for pizza") under-prioritized despite financial impact |
| **L17** | `sentiment` | `Concerned` | `Neutral` | 6-day transit delay ("Parcel stuck in Mumbai") missed concern signal |
| **L18** | `sentiment` | `Concerned` | `Neutral` | Water-damaged package ("Phone box soaked in rain") missed concern signal |
| **L20** | `priority` | `P4` | `P3` | Minor profile typo fix ("Update name typo on account") slightly over-prioritized |

### Key Takeaways & Next Steps

1. **Sentiment Calibration (Primary Bottleneck — 70.0%):** 6 of the 8 total misses involve `sentiment`, particularly distinguishing `Concerned` vs. `Neutral` on delayed/damaged shipments (`L17`, `L18`) and billing discrepancies (`L07`, `L13`).
2. **Pre-Order Delivery Routing (`L05`):** Adding pincode/serviceability keywords (`deliver to`, `pincode`, `serviceable`) to the `Delivery` / `Logistics Team` rule set will bring both Category and Team accuracy to **100%**.
3. **Duplicate Billing Priority (`L13`):** Ensuring double-debit / duplicate charge patterns trigger `P2` priority will align financial errors with SLA urgency.