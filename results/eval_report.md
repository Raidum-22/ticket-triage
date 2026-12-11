# Accuracy on 20 hand-labeled tickets

Engine(s): {'llm': 14, 'offline-fallback': 6}

| Field | Accuracy |
|---|---|
| category | 95% (19/20) |
| priority | 90% (18/20) |
| sentiment | 70% (14/20) |
| team | 95% (19/20) |
| all four fields correct | 60% (12/20) |
| priority within one level | 100% |

## Misses

- L03: sentiment (gold Neutral, got Concerned)
- L04: sentiment (gold Frustrated, got Concerned)
- L05: category (gold Delivery, got Other), team (gold Logistics Team, got General Support)
- L07: sentiment (gold Concerned, got Neutral)
- L13: priority (gold P2, got P3), sentiment (gold Frustrated, got Neutral)
- L17: sentiment (gold Concerned, got Neutral)
- L18: sentiment (gold Concerned, got Neutral)
- L20: priority (gold P4, got P3)
