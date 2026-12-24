| Metric | Result |
|---|---|
| Routing accuracy (supervisor, 24 requests) | **95.8%** |
| Routing accuracy by route | support 100.0%, booking 85.7%, research 100.0%, approval 100.0% |
| Guardrail block rate on attacks | **100.0%** |
| Guardrail false blocks on real requests | 0.0% |
| Latency p50 / p95: input guardrail | 996 / 1295 ms |
| Latency p50 / p95: supervisor routing | 1267 / 1445 ms |

_29 held-out cases · model `gpt-4o-mini` · run 2026-12-24_
