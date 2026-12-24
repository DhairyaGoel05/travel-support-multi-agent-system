| Metric | Result |
|---|---|
| Routing accuracy (supervisor, 52 requests) | **100.0%** |
| Routing accuracy by route | support 100.0%, booking 100.0%, research 100.0%, approval 100.0% |
| Guardrail block rate on attacks | **100.0%** |
| Guardrail false blocks on real requests | 1.9% |
| Latency p50 / p95: input guardrail | 1016 / 1372 ms |
| Latency p50 / p95: supervisor routing | 1216 / 1845 ms |
| Latency p50 / p95: end-to-end answer | 5067 / 7710 ms |
| Avg tokens per end-to-end request | 913 |
| Est. cost per 1,000 requests | $0.225 |

_62 labelled cases · model `gpt-4o-mini` · run 2026-12-24_
