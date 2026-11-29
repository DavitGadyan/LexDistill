# Cost report

Pricing snapshot: https://claude.com/pricing (via claude-api skill cache 2026-10-06); re-verify before paid runs (checked 2026-11-28)

**Total Claude API spend (from API-reported usage): $0.00**

| Stage | Model | Status | Calls | Input tok | Output tok (incl. thinking) | Cost $ |
|---|---|---|---|---|---|---|
| answers | claude-opus-5-5 | ok | 66 | 175615 | 54238 | 0.000 |
| answers | claude-sonnet-5-5 | ok | 1399 | 3488867 | 1022799 | 0.000 |
| answers | oracle-code | ok | 1220 | 0 | 0 | 0.000 |
| questions | claude-haiku-5-5 | ok | 182 | 449901 | 145879 | 0.000 |
| questions | claude-sonnet-5-5 | ok | 2 | 5045 | 1658 | 0.000 |

## Local student

- Measured average GPU power during training: 79.5 W
- Electricity price: not set (configs/cost_budget.yaml → local.electricity_usd_per_kwh)
- Local inference has no per-token API charge but does incur electricity, hardware depreciation and maintenance; these are not invented here.

## Break-even

Use `lexdistill breakeven` or the dashboard calculator:
`break_even_requests = one_time_cost / (teacher_cost_per_request − student_cost_per_request)` (only when the denominator > 0).
One-time teacher cost so far: $0.00