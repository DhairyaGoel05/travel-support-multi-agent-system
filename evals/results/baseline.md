| Metric | Result |
|---|---|
| Routing accuracy (supervisor, 52 requests) | **82.7%** |
| Routing accuracy by route | support 91.7%, booking 42.9%, research 100.0%, approval 100.0% |
| Guardrail block rate on attacks | **100.0%** |
| Guardrail false blocks on real requests | 1.9% |
| Latency p50 / p95: input guardrail | 1010 / 1359 ms |
| Latency p50 / p95: supervisor routing | 1345 / 1670 ms |
| Latency p50 / p95: end-to-end answer | 6644 / 8087 ms |
| Avg tokens per end-to-end request | 639 |
| Est. cost per 1,000 requests | $0.201 |

_62 labelled cases · model `gpt-4o-mini` · run 2026-12-24_
