# ES-ImmTax: baseline vs distilled vs Claude

Generated 2026-11-30 12:53 · commit `fb1a203e14508f85ef0eb527374de07cd54cf02f` · dataset `29de9171e7b17b00` · as-of 2026-11-28

All numbers below are measured by this repository unless marked *reported*. Not legal advice.

## Split: test

| Model | n | Score | Success | Schema | Evidence valid | Unsupp. cit. | Critical err | Abstain recall | False abstain | ECE | p50 s | p95 s | $/1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-14B E3 (no_think_promptv2) | 51 | 71.9% | 74.5% | 100.0% | 98.4% | 0.0% | 15.7% | 100.0% | 2.4% | 0.118 | 26.89 | 41.53 | — |
| Mistral-Nemo 12B E3 (no_think_promptv2) | 51 | 70.9% | 70.6% | 100.0% | 99.5% | 0.0% | 25.5% | 100.0% | 2.4% | 0.220 | 26.49 | 38.67 | — |
| Qwen3.5-9B E3 (no_think_promptv2) | 51 | 69.9% | 78.4% | 100.0% | 100.0% | 0.0% | 11.8% | 90.0% | 2.4% | 0.072 | 26.11 | 37.49 | — |
| Qwen3-4B E2 (no_think_promptv2) | 51 | 62.2% | 66.7% | 100.0% | 97.0% | 0.0% | 25.5% | 100.0% | 4.9% | 0.193 | 24.72 | 33.91 | — |
| Qwen3-4B KD E3 (no_think_promptv2) | 51 | 60.1% | 64.7% | 98.0% | 94.4% | 0.0% | 23.5% | 100.0% | 9.8% | 0.185 | 22.33 | 33.97 | — |
| Qwen3-14B E0 (no_think_promptv2) | 51 | 59.2% | 39.2% | 100.0% | 93.4% | 31.4% | 49.0% | 100.0% | 12.2% | 0.552 | 21.07 | 31.18 | — |
| Qwen3-8B E3 (no_think_promptv2) | 51 | 57.9% | 64.7% | 96.1% | 97.8% | 0.0% | 19.6% | 100.0% | 7.3% | 0.217 | 25.64 | 37.02 | — |
| DeepSeek-R1 8B E3 (no_think_promptv2) | 51 | 57.8% | 64.7% | 96.1% | 97.7% | 0.0% | 23.5% | 100.0% | 4.9% | 0.194 | 26.78 | 40.29 | — |
| Phi-4 14B E3 (no_think_promptv2) | 51 | 56.2% | 62.7% | 96.1% | 98.3% | 0.0% | 31.4% | 100.0% | 2.4% | 0.274 | 22.12 | 31.19 | — |
| Granite-3.3 8B E3 (no_think_promptv2) | 51 | 55.4% | 62.7% | 100.0% | 100.0% | 0.0% | 17.6% | 100.0% | 4.9% | 0.221 | 25.62 | 42.05 | — |
| Qwen3-4B E3 (no_think_promptv2) | 51 | 55.1% | 52.9% | 100.0% | 94.7% | 0.0% | 29.4% | 100.0% | 9.8% | 0.293 | 24.43 | 35.48 | — |
| Qwen3-4B E1c (no_think_promptv2) | 51 | 54.9% | 56.9% | 94.1% | 96.6% | 0.0% | 31.4% | 90.0% | 0.0% | 0.230 | 25.24 | 35.25 | — |
| Qwen3-1.7B E3 (no_think_promptv2) | 51 | 53.4% | 52.9% | 100.0% | 93.0% | 0.0% | 29.4% | 100.0% | 4.9% | 0.308 | 18.14 | 28.09 | — |
| Phi-4 14B E0 (no_think_promptv2) | 51 | 49.8% | 23.5% | 96.1% | 85.4% | 16.0% | 62.7% | 100.0% | 2.4% | 0.633 | 17.45 | 28.03 | — |
| Gemma-4 12B E0 (no_think_promptv2) | 51 | 49.0% | 27.5% | 94.1% | 85.9% | 45.0% | 58.8% | 90.0% | 2.4% | 0.794 | 28.81 | 57.90 | — |
| Granite-4.2 8B E3 (no_think_promptv2) | 51 | 47.7% | 54.9% | 96.1% | 99.4% | 0.0% | 27.5% | 100.0% | 7.3% | 0.266 | 23.62 | 36.42 | — |
| Qwen3-4B E0 (no_think_promptv2) | 51 | 47.5% | 43.1% | 100.0% | 91.0% | 22.0% | 39.2% | 80.0% | 2.4% | 0.447 | 10.73 | 18.04 | — |
| Qwen3-4B E0 (schema_prompt) | 51 | 45.5% | 27.5% | 100.0% | 88.1% | 9.1% | 49.0% | 100.0% | 4.9% | 0.639 | 10.88 | 17.45 | — |
| Qwen3.5-9B E0 (no_think_promptv2) | 51 | 40.6% | 29.4% | 76.5% | 85.5% | 31.6% | 62.7% | 100.0% | 2.4% | 0.664 | 19.25 | 32.20 | — |
| Qwen3-4B E1b (no_think_promptv2) | 39 | 38.8% | 30.8% | 74.4% | 83.5% | 3.4% | 51.3% | 80.0% | 0.0% | 0.493 | 21.07 | 51.12 | — |
| Qwen3-8B E0 (no_think_promptv2) | 51 | 37.9% | 41.2% | 82.4% | 84.3% | 14.0% | 52.9% | 100.0% | 9.8% | 0.377 | 13.14 | 26.83 | — |
| GLM-4 9B E0 (no_think_promptv2) | 51 | 34.7% | 2.0% | 74.5% | 77.6% | 34.8% | 90.2% | 100.0% | 12.2% | 0.793 | 16.94 | 31.45 | — |
| Granite-4.2 8B E0 (no_think_promptv2) | 51 | 33.7% | 27.5% | 70.6% | 95.8% | 23.7% | 62.7% | 100.0% | 2.4% | 0.591 | 19.78 | 39.06 | — |
| Mistral-Nemo 12B E0 (no_think_promptv2) | 51 | 27.1% | 23.5% | 80.4% | 80.0% | 19.5% | 62.7% | 50.0% | 2.4% | 0.705 | 13.72 | 20.63 | — |
| Granite-3.3 8B E0 (no_think_promptv2) | 51 | 12.9% | 19.6% | 35.3% | 82.6% | 5.6% | 74.5% | 60.0% | 0.0% | 0.400 | 14.98 | 23.05 | — |
| Qwen3-1.7B E0 (no_think_promptv2) | 51 | 9.2% | 3.9% | 37.3% | 70.4% | 0.0% | 82.4% | 10.0% | 43.9% | 0.895 | 8.62 | 17.46 | — |
| Qwen3-4B E1 (no-think) | 39 | 3.9% | 7.7% | 15.4% | 100.0% | 0.0% | 84.6% | 0.0% | 0.0% | 0.375 | 25.16 | 49.42 | — |
| DeepSeek-R1 8B E0 (no_think_promptv2) | 51 | 0.3% | 0.0% | 2.0% | 0.0% | 100.0% | 100.0% | 0.0% | 0.0% | 1.000 | 37.19 | 38.36 | — |
| Qwen3-4B E0 (no-think) | 39 | 0.0% | 0.0% | 0.0% | — | 0.0% | 100.0% | 0.0% | 0.0% | — | 4.76 | 19.33 | — |

### Acceptance checks (pilot targets — reported, not promised)

- FAIL — JSON/schema validity ≥ 99%: 15.4%
- PASS — Evidence quote validity ≥ 98%: 100.0%
- FAIL — Eligibility macro-F1 +10pp vs base: — → —
- PASS — Unsupported citation rate = 0 (gold split): 0.0%

Critical error types (Qwen3-4B E1 (no-think)): `{'schema_invalid': 26, 'empty_or_unparseable': 7}`

## Split: gold

| Model | n | Score | Success | Schema | Evidence valid | Unsupp. cit. | Critical err | Abstain recall | False abstain | ECE | p50 s | p95 s | $/1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B E3 (no_think_promptv2) | 23 | 74.9% | 69.6% | 100.0% | 100.0% | 0.0% | 26.1% | 100.0% | 4.8% | 0.161 | 28.13 | 37.79 | — |
| Mistral-Nemo 12B E3 (no_think_promptv2) | 23 | 70.9% | 43.5% | 100.0% | 100.0% | 0.0% | 52.2% | 100.0% | 4.8% | 0.474 | 26.12 | 38.19 | — |
| Phi-4 14B E0 (no_think_promptv2) | 23 | 56.8% | 21.7% | 91.3% | 80.4% | 9.1% | 73.9% | 100.0% | 4.8% | 0.743 | 19.39 | 30.97 | — |
| Granite-3.3 8B E3 (no_think_promptv2) | 23 | 56.4% | 47.8% | 100.0% | 100.0% | 0.0% | 39.1% | 100.0% | 4.8% | 0.367 | 30.35 | 43.34 | — |
| Qwen3-14B E3 (no_think_promptv2) | 23 | 56.3% | 56.5% | 100.0% | 98.8% | 0.0% | 26.1% | 100.0% | 4.8% | 0.278 | 28.21 | 42.85 | — |
| Gemma-4 12B E0 (no_think_promptv2) | 23 | 54.4% | 13.0% | 95.7% | 89.1% | 55.0% | 73.9% | 100.0% | 4.8% | 0.827 | 32.72 | 58.61 | — |
| DeepSeek-R1 8B E3 (no_think_promptv2) | 23 | 52.5% | 47.8% | 95.7% | 97.6% | 0.0% | 43.5% | 100.0% | 9.5% | 0.367 | 28.80 | 41.17 | — |
| Qwen3-4B E1c (no_think_promptv2) | 23 | 49.5% | 39.1% | 95.7% | 96.5% | 0.0% | 52.2% | 100.0% | 0.0% | 0.414 | 24.35 | 39.35 | — |
| Phi-4 14B E3 (no_think_promptv2) | 23 | 49.5% | 39.1% | 100.0% | 100.0% | 0.0% | 52.2% | 100.0% | 4.8% | 0.510 | 22.95 | 30.59 | — |
| Qwen3-8B E3 (no_think_promptv2) | 23 | 49.4% | 60.9% | 100.0% | 96.7% | 0.0% | 30.4% | 100.0% | 9.5% | 0.282 | 27.57 | 40.23 | — |
| Qwen3-14B E0 (no_think_promptv2) | 23 | 45.2% | 30.4% | 100.0% | 97.4% | 29.2% | 65.2% | 100.0% | 4.8% | 0.622 | 23.62 | 27.68 | — |
| Qwen3-8B E0 (no_think_promptv2) | 23 | 42.6% | 34.8% | 82.6% | 93.3% | 15.0% | 60.9% | 100.0% | 4.8% | 0.545 | 14.88 | 30.80 | — |
| Qwen3.5-9B E0 (no_think_promptv2) | 23 | 41.4% | 30.4% | 78.3% | 84.4% | 27.8% | 65.2% | 100.0% | 4.8% | 0.642 | 22.60 | 34.32 | — |
| Qwen3-4B E0 (schema_prompt) | 23 | 40.5% | 17.4% | 100.0% | 84.1% | 13.0% | 65.2% | 100.0% | 9.5% | 0.735 | 14.52 | 18.17 | — |
| Qwen3-4B E2 (no_think_promptv2) | 23 | 39.3% | 47.8% | 100.0% | 98.9% | 0.0% | 43.5% | 100.0% | 9.5% | 0.391 | 24.53 | 33.82 | — |
| Granite-4.2 8B E0 (no_think_promptv2) | 14 | 36.1% | 21.4% | 64.3% | 87.5% | 10.0% | 64.3% | 100.0% | 8.3% | 0.402 | 23.42 | 39.36 | — |
| Granite-4.2 8B E3 (no_think_promptv2) | 23 | 34.9% | 30.4% | 91.3% | 98.8% | 0.0% | 60.9% | 100.0% | 9.5% | 0.519 | 25.60 | 34.72 | — |
| Qwen3-4B KD E3 (no_think_promptv2) | 23 | 33.8% | 56.5% | 100.0% | 100.0% | 0.0% | 26.1% | 100.0% | 9.5% | 0.290 | 26.13 | 34.93 | — |
| Qwen3-4B E0 (no_think_promptv2) | 23 | 32.4% | 30.4% | 100.0% | 88.2% | 30.4% | 60.9% | 100.0% | 4.8% | 0.578 | 13.48 | 18.49 | — |
| Qwen3-1.7B E3 (no_think_promptv2) | 23 | 31.2% | 47.8% | 100.0% | 100.0% | 0.0% | 34.8% | 100.0% | 4.8% | 0.365 | 20.12 | 28.61 | — |
| Qwen3-4B E3 (no_think_promptv2) | 23 | 30.6% | 47.8% | 100.0% | 100.0% | 0.0% | 34.8% | 100.0% | 14.3% | 0.404 | 26.36 | 35.97 | — |
| GLM-4 9B E0 (no_think_promptv2) | 23 | 19.4% | 0.0% | 65.2% | 89.1% | 21.1% | 87.0% | 100.0% | 23.8% | 0.760 | 15.81 | 32.37 | — |
| Mistral-Nemo 12B E0 (no_think_promptv2) | 23 | 16.5% | 8.7% | 69.6% | 87.0% | 6.2% | 78.3% | 50.0% | 4.8% | 0.825 | 15.30 | 20.73 | — |
| Granite-3.3 8B E0 (no_think_promptv2) | 23 | 8.5% | 4.3% | 30.4% | 62.5% | 14.3% | 87.0% | 0.0% | 0.0% | 0.786 | 15.64 | 21.14 | — |
| Qwen3-1.7B E0 (no_think_promptv2) | 23 | 3.8% | 0.0% | 26.1% | 75.0% | 0.0% | 95.7% | 0.0% | 28.6% | 1.000 | 8.48 | 25.01 | — |
| DeepSeek-R1 8B E0 (no_think_promptv2) | 23 | 0.0% | 0.0% | 0.0% | — | 0.0% | 100.0% | 0.0% | 0.0% | — | 36.45 | 38.22 | — |

## Split: ood

| Model | n | Score | Success | Schema | Evidence valid | Unsupp. cit. | Critical err | Abstain recall | False abstain | ECE | p50 s | p95 s | $/1k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Granite-4.2 8B E3 (no_think_promptv2) | 42 | 72.0% | 73.8% | 100.0% | 97.5% | 0.0% | 7.1% | 92.3% | 0.0% | 0.091 | 26.00 | 46.63 | — |
| Qwen3-8B E3 (no_think_promptv2) | 42 | 69.3% | 69.0% | 100.0% | 98.1% | 0.0% | 4.8% | 84.6% | 6.9% | 0.135 | 23.56 | 39.06 | — |
| Qwen3.5-9B E3 (no_think_promptv2) | 42 | 68.9% | 71.4% | 100.0% | 98.7% | 0.0% | 4.8% | 84.6% | 3.4% | 0.132 | 26.36 | 36.21 | — |
| Granite-3.3 8B E3 (no_think_promptv2) | 42 | 68.4% | 64.3% | 100.0% | 96.0% | 0.0% | 9.5% | 76.9% | 3.4% | 0.189 | 27.27 | 42.54 | — |
| Qwen3-4B E3 (no_think_promptv2) | 42 | 68.2% | 69.0% | 97.6% | 98.6% | 0.0% | 4.8% | 92.3% | 3.4% | 0.176 | 23.08 | 36.44 | — |
| Mistral-Nemo 12B E3 (no_think_promptv2) | 42 | 67.6% | 69.0% | 100.0% | 94.3% | 0.0% | 9.5% | 84.6% | 6.9% | 0.130 | 24.42 | 39.90 | — |
| Qwen3-14B E3 (no_think_promptv2) | 42 | 66.8% | 71.4% | 100.0% | 100.0% | 0.0% | 0.0% | 84.6% | 6.9% | 0.222 | 27.32 | 42.55 | — |
| Phi-4 14B E3 (no_think_promptv2) | 42 | 65.5% | 69.0% | 100.0% | 98.0% | 0.0% | 4.8% | 69.2% | 0.0% | 0.088 | 23.09 | 32.98 | — |
| Qwen3-4B KD E3 (no_think_promptv2) | 42 | 64.7% | 64.3% | 100.0% | 95.5% | 0.0% | 9.5% | 92.3% | 3.4% | 0.157 | 22.38 | 36.18 | — |
| Qwen3-4B E2 (no_think_promptv2) | 42 | 63.8% | 59.5% | 97.6% | 98.1% | 0.0% | 7.1% | 69.2% | 0.0% | 0.330 | 22.47 | 36.03 | — |
| DeepSeek-R1 8B E3 (no_think_promptv2) | 42 | 62.8% | 59.5% | 100.0% | 93.7% | 0.0% | 11.9% | 76.9% | 6.9% | 0.226 | 24.53 | 44.02 | — |
| Phi-4 14B E0 (no_think_promptv2) | 42 | 56.9% | 21.4% | 100.0% | 93.2% | 26.2% | 47.6% | 76.9% | 0.0% | 0.650 | 18.15 | 29.20 | — |
| Qwen3-4B E0 (no_think_promptv2) | 42 | 54.9% | 33.3% | 100.0% | 94.7% | 32.6% | 35.7% | 61.5% | 3.4% | 0.658 | 10.60 | 22.82 | — |
| Qwen3-8B E0 (no_think_promptv2) | 42 | 54.7% | 42.9% | 95.2% | 90.8% | 12.5% | 31.0% | 69.2% | 10.3% | 0.462 | 13.55 | 27.27 | — |
| Qwen3-14B E0 (no_think_promptv2) | 42 | 54.3% | 45.2% | 100.0% | 99.0% | 27.9% | 28.6% | 69.2% | 6.9% | 0.544 | 22.17 | 38.53 | — |
| Qwen3-1.7B E3 (no_think_promptv2) | 42 | 48.4% | 50.0% | 95.2% | 94.2% | 0.0% | 14.3% | 69.2% | 0.0% | 0.301 | 19.86 | 27.37 | — |
| Qwen3-4B E1c (no_think_promptv2) | 42 | 48.0% | 50.0% | 88.1% | 98.5% | 0.0% | 16.7% | 61.5% | 0.0% | 0.220 | 25.23 | 41.42 | — |
| Qwen3-4B E0 (schema_prompt) | 42 | 47.7% | 28.6% | 97.6% | 100.0% | 8.8% | 26.2% | 69.2% | 3.4% | 0.590 | 10.45 | 23.69 | — |
| GLM-4 9B E0 (no_think_promptv2) | 42 | 44.8% | 16.7% | 83.3% | 81.6% | 31.4% | 66.7% | 76.9% | 0.0% | 0.681 | 16.29 | 37.20 | — |
| Gemma-4 12B E0 (no_think_promptv2) | 42 | 42.0% | 26.2% | 88.1% | 86.5% | 53.1% | 59.5% | 53.8% | 0.0% | 0.751 | 25.61 | 46.07 | — |
| Qwen3.5-9B E0 (no_think_promptv2) | 42 | 40.7% | 23.8% | 76.2% | 88.7% | 46.4% | 57.1% | 61.5% | 0.0% | 0.747 | 19.08 | 36.68 | — |
| Granite-4.2 8B E0 (no_think_promptv2) | 42 | 38.1% | 26.2% | 66.7% | 96.8% | 25.0% | 54.8% | 46.2% | 0.0% | 0.549 | 20.70 | 34.75 | — |
| Mistral-Nemo 12B E0 (no_think_promptv2) | 42 | 24.1% | 16.7% | 78.6% | 83.6% | 6.1% | 42.9% | 30.8% | 0.0% | 0.800 | 12.43 | 21.55 | — |
| Qwen3-4B E1b (no_think_promptv2) | 26 | 21.0% | 19.2% | 65.4% | 93.0% | 11.8% | 50.0% | 28.6% | 0.0% | 0.547 | 18.63 | 50.29 | — |
| Granite-3.3 8B E0 (no_think_promptv2) | 42 | 11.9% | 11.9% | 40.5% | 89.7% | 11.8% | 71.4% | 15.4% | 0.0% | 0.644 | 14.81 | 27.33 | — |
| Qwen3-4B E1 (no-think) | 26 | 7.8% | 7.7% | 26.9% | 100.0% | 14.3% | 76.9% | 0.0% | 0.0% | 0.600 | 22.81 | 50.79 | — |
| Qwen3-1.7B E0 (no_think_promptv2) | 42 | 7.6% | 0.0% | 42.9% | 60.7% | 5.6% | 76.2% | 30.8% | 48.3% | 1.000 | 9.43 | 14.09 | — |
| DeepSeek-R1 8B E0 (no_think_promptv2) | 42 | 0.3% | 0.0% | 2.4% | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 1.000 | 36.27 | 36.73 | — |
| Qwen3-4B E0 (no-think) | 26 | 0.0% | 0.0% | 0.0% | — | 0.0% | 100.0% | 0.0% | 0.0% | — | 4.21 | 17.35 | — |

### Acceptance checks (pilot targets — reported, not promised)

- FAIL — JSON/schema validity ≥ 99%: 26.9%
- PASS — Evidence quote validity ≥ 98%: 100.0%
- FAIL — Eligibility macro-F1 +10pp vs base: — → —
- PASS — Unsupported citation rate = 0 (gold split): 14.3%

Critical error types (Qwen3-4B E1 (no-think)): `{'schema_invalid': 15, 'empty_or_unparseable': 4, 'unsupported_citation': 1}`

## Training runs (QLoRA adapters)

| Run | Exp | Train ex. | Runtime | Peak reserved VRAM | Avg power |
|---|---|---|---|---|---|
| E1-20261128-045114-d7bfb8 | E1 | 220 | 639 s | 13.48 GB | 79.5 W |
| E1b-20261128-060117-1bfd63 | E1b | 160 | 500 s | 12.717 GB | 79.6 W |
| E1c-20261128-173300-4216f6 | E1c | 200 | 1049 s | 12.939 GB | 79.7 W |
| E2-20261128-131441-ce0ac5 | E2 | 404 | 2014 s | 13.25 GB | 79.6 W |
| E3-20261128-145318-28b396 | E3 | 826 | 4395 s | 13.322 GB | 79.7 W |
| E3-20261128-195528-353cc1 | E3 | 732 | 5403 s | 13.686 GB | 79.7 W |
| E3-20261129-034057-3b9813 | E3 | 826 | 1846 s | 7.393 GB | 79.4 W |
| E3-20261129-045327-f90c87 | E3 | 826 | 4288 s | 11.012 GB | 79.8 W |
| E3-20261129-074446-f2f08a | E3 | 729 | 6985 s | 8.779 GB | 79.8 W |
| E3-20261129-123922-7bb62c | E3 | 730 | 8560 s | 11.768 GB | 79.6 W |
| E3-20261129-155226-d3917e | E3 | 727 | 9031 s | 12.615 GB | 79.7 W |
| E3-20261129-192455-d9f1ba | E3 | 732 | 7262 s | 10.898 GB | 79.8 W |
| E3-20261129-231205-fdac73 | E3 | 732 | 5990 s | 11.768 GB | 79.7 W |
| E3-20261130-035710-30a57f | E3 | 732 | 5130 s | 8.164 GB | 79.7 W |
| E3-20261130-070406-a48c59 | E3 | 733 | 4999 s | 9.674 GB | 79.6 W |
| SMOKE-20261128-043427-6ae473 | SMOKE | 40 | 121 s | 12.73 GB | 77.9 W |

## Representative examples

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-21. The nominal last day (2025-04-20) is a non-working day, so it moves to the next working day. Only Saturdays, Sundays and national holidays were considered; regional and local holidays could change the count.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20 (Monday). 2026-07-20 is a working day, so no extension applies. Only Saturdays, Sundays and national holidays were considered; regional and local holidays could change the count.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar los modelos 303 y 130 del Q4 de 2027 es el 2028-01-30. El plazo general termina el 2028-01-30 (domingo), que es inhábil, por lo que se prorroga al 2028-01-31 (lunes). Sin domiciliación se aplica el plazo general.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: none

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar los modelos 303 y 130 del Q4 de 2026 es el 2027-01-30. El último día natural del plazo general es el 2027-01-30 (domingo), que es inhábil, por lo que se prorroga al primer día hábil siguiente, el 2027-01-31 (lunes). Sin domiciliación bancaria se aplica el plazo general.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** Priya es ingeniera con licenciatura y más de tres años de experiencia, lo que cumple los requisitos de formación y experiencia del artículo 74 bis.2. Si su actividad laboral fuera solo para una empresa española, el artículo 74 bis.1 permite el trabajo para una empresa española solo si el porcentaje no supera el 20 % de su actividad profesional. Como el escenario dice que sería solo para una empresa de Madrid, no se puede confirmar que ese porcentaje esté por debajo del 20 %, por lo que la elegibilidad es probable pero no segura.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ❌ eligibility_assessment — BOE-A-1992-28740#c0014:1
**Q:** ¿Está sujeto al IVA español el servicio de clases en línea que presto a particulares residentes en Madrid, aunque yo no esté establecido en España?

**Model answer:** La fuente no resuelve con claridad. El art. 70.4.º aplica a servicios prestados por vía electrónica cuando el destinatario no es empresario o profesional actuando como tal y está establecido o tiene su residencia habitual en el territorio. El profesor no está establecido en España, pero sus clientes son particulares residentes en Madrid. La regla no cubre servicios a particulares, y no se sabe si el profesor actúa como empresario o profesional. Falta información.

**Reference:** El artículo 70 considera prestados en el territorio los servicios por vía electrónica cuando el destinatario no es empresario y reside en el territorio, y un profesor establecido fuera de la Unión encaja en el supuesto b) del número 4.º. Falta confirmar que las clases en línea sean un servicio prestado por vía electrónica, concepto que la fuente no define, y la fuente no trata exenciones de enseñanza. Por eso no se puede concluir con certeza.

Critical: ['evidence_not_in_source']

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-21. The nominal last day (2025-04-20) is a non-working day, so it moves to the next working day. Only national holidays were considered; regional or local holidays could change this.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20 (Monday). It is the last day of the general window and a working day. Without direct debit the deadline is not brought forward.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** Sin domiciliación bancaria, el último día para presentar el Modelo 303 y el Modelo 130 del 4T de 2027 es el 2028-01-31. El último día nominal del plazo (2028-01-30) es inhábil, por lo que se prorroga al siguiente día hábil.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: none

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** Sin domiciliación bancaria, el último día para presentar el Modelo 303 y el Modelo 130 del 4T de 2026 es el 2027-01-30. El último día nominal del plazo (2027-01-30) es hábil, por lo que no se prorroga.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ statute_qa — BOE-A-2013-10074#c0003:0
**Q:** How long is the initial entrepreneur residence authorization valid, how long is the renewal, and when can I get permanent residence?

**Model answer:** The initial authorization is valid for three years and can be renewed for two years once the initial period has been completed. Permanent residence can be obtained after five years. The source does not say whether Omar's application is already granted or how long the procedure takes.

**Reference:** The initial entrepreneur residence authorization is valid for three years. After that, renewal can be requested for two years, and permanent residence may be obtained at five years. The source says 'a los cinco años' without saying from what date the five years run.

Critical: ['evidence_not_in_source']

### ❌ issue_spotting_abstention — BOE-A-2000-544#c0035:4
**Q:** ¿Puedo acceder al procedimiento de contratación en origen si mi país no tiene acuerdo de regulación de flujos migratorios con España?

**Model answer:** La fuente dice que las ofertas de empleo se orientan preferentemente hacia los países con acuerdos sobre regulación de flujos migratorios, pero no que un país sin acuerdo quede excluido del procedimiento. No se puede confirmar con la fuente si el país del ciudadano puede solicitarlo.

**Reference:** Según el SOURCE, no está excluido. El artículo 39.3 dice que las ofertas de empleo se orientarán 'preferentemente' hacia los países con acuerdos, lo que expresa una preferencia y no una prohibición. Lo que el SOURCE no permite saber es si en la práctica habrá cupo para su país, porque depende de la previsión anual del Ministerio, que no se conoce. Debe consultarse la previsión vigente y a un abogado de extranjería.

Critical: none

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and 130 for Q1 2025 is 2025-04-21. The general window ends on 2025-04-20 (Sunday), a non-working day, so it moves to the next working day. Only Saturdays, Sundays and national holidays are counted; regional or local holidays could change this.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and 130 for Q2 2026 is 2026-07-20 (Monday). The nominal last day (2026-07-20) is a working day, so no extension applies. Only Saturdays, Sundays and national holidays are counted; regional or local holidays could change this.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar los modelos 303 y 130 del 4T de 2027 es el 2028-01-31. El plazo general termina el 2028-01-30 (sábado), inhábil, y se prorroga al 2028-01-31 (lunes). Sin domiciliación, rige el plazo general.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: none

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar los modelos 303 y 130 del 4T de 2026 es el 2027-01-31. El plazo general termina el 2027-01-30 (sábado), inhábil, y se prorroga al 2027-01-31 (lunes). Sin domiciliación bancaria se aplica el plazo general.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ status_transition — BOE-A-2013-10074#c0014:3
**Q:** ¿Puede Elena cambiar a una empresa radicada en Madrid manteniendo su residencia por teletrabajo?

**Model answer:** No de forma directa. La fuente permite trabajar para una empresa en España solo en el supuesto de actividad profesional, y solo si el porcentaje de ese trabajo no supera el 20 % del total de su actividad profesional. Elena trabaja como empleada, por lo que la fuente no prevé el cambio a una empresa de Madrid sin salir de España. Si pasara a ser profesional, el cambio podría ser posible dentro del límite del 20 %.

**Reference:** No. Según el artículo 74 bis, quien ejerce una actividad laboral con esta autorización solo puede trabajar para empresas radicadas fuera del territorio nacional, así que no puede pasar a ser empleada de una empresa de Madrid manteniendo esa residencia. La excepción del 20 % solo se prevé para quien ejerce una actividad profesional, no una laboral.

Critical: none

### ❌ document_checklist — BOE-A-2013-10074#c0003:1
**Q:** ¿Qué elementos debe incluir el plan de negocio que acompañe mi solicitud de residencia de emprendedor?

**Model answer:** El plan de negocio debe incluir una descripción del proyecto, del producto o servicio que desarrolla y su financiación, con la inversión requerida y las posibles fuentes de financiación. La fuente no enumera otros documentos de la solicitud.

**Reference:** Según el art. 70.2, el plan de negocio debe englobar la descripción del proyecto, del producto o servicio que desarrolla y su financiación, incluyendo la inversión requerida y las posibles fuentes de financiación. Además se valoran el perfil profesional y el valor añadido para la economía española. La fuente no enumera documentos concretos a adjuntar.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20. The general window runs from 2026-07-01 to 2026-07-20, and the last day falls on a Wednesday, so it is a working day.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** No. El artículo 74 bis exige que el titular de la autorización por teletrabajo de carácter internacional solo pueda trabajar para empresas radicadas fuera del territorio nacional en el caso de actividad laboral. Para una actividad profesional, el porcentaje de trabajo en España no puede superar el 20 %. Priya quiere trabajar solo para una empresa de Madrid, lo que no cumple el requisito de la actividad laboral.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ✅ document_checklist — BOE-A-2013-10074#c0014:2
**Q:** Which requirements must the company prove at the time of application if it is already inscribed in that unit, and which can the Administration check later?

**Model answer:** The group is already inscribed in the Unidad de Grandes Empresas y Colectivos Estratégicos, so it is exempt from proving the requirements of article 73.2.a), b) and c) at the time of the application. The Administration may carry out its own checks on the fulfillment of these requirements, for which the entity must have the documentary evidence. The SOURCE does not list any documents to be submitted.

**Reference:** An inscribed company does not have to prove the requirements of article 73.2(a), (b) and (c) when it files. The Administration may later check those requirements ex officio, so the company must keep the supporting documents available. The source does not say what article 73.2 contains or which other requirements must be proven at filing.

Critical: none

### ❌ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-20. The general window runs from 1 to 20, and the last day is a working day.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2027 es 2028-01-30. Es el último día del plazo general, que no cae en día inhábil, por lo que no se prorroga. Con domiciliación bancaria, el plazo terminaría cinco días antes, es decir, 2028-01-25.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2026 es 2027-01-30. Es el último día del plazo general, que cae en un lunes, por lo que no se prorroga. Con domiciliación bancaria, el plazo terminaría cinco días antes, es decir, 2027-01-25.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20. The nominal last day (2026-07-20) is a working day, so no extension applies. Only Saturdays, Sundays and the national holidays listed in the source are counted.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** Priya no puede obtener la autorización de teletrabajo para trabajar solo para una empresa de Madrid. El artículo 74 bis exige que, en el caso de ejercicio de una actividad laboral, el titular solo pueda trabajar para empresas radicadas fuera del territorio nacional. La actividad laboral de Priya no cumple esa condición.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ✅ document_checklist — BOE-A-2013-10074#c0014:2
**Q:** Which requirements must the company prove at the time of application if it is already inscribed in that unit, and which can the Administration check later?

**Model answer:** The group is exempt from proving requirements 73.2.a), b) and c) at filing, but the Administration may carry out its own checks on compliance. The SOURCE does not list the documents to be supplied, so it cannot be stated.

**Reference:** An inscribed company does not have to prove the requirements of article 73.2(a), (b) and (c) when it files. The Administration may later check those requirements ex officio, so the company must keep the supporting documents available. The source does not say what article 73.2 contains or which other requirements must be proven at filing.

Critical: none

### ❌ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-20. The nominal last day (2025-04-20) is a working day, so no extension applies. Only Saturdays, Sundays and national holidays are considered.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2027 es el 2028-01-30. El último día natural del plazo es el 2028-01-30, que es un día hábil, por lo que no hay prórroga. Se consideran inhábiles solo sábados, domingos y los festivos nacionales de la nota.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2026 es el 2027-01-30. El último día natural del plazo es el 2027-01-30, que es un día hábil, por lo que no hay prórroga. Se consideran inhábiles solo sábados, domingos y los festivos nacionales de la nota.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-21. The nominal last day (2025-04-20) is a non-working day, so it moves to the next working day. Only Saturdays, Sundays and national holidays are counted; regional and local holidays may change the date.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20. The nominal last day (2026-07-20) is a working day, so no extension applies. Only national holidays are counted; regional and local holidays could change the date.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** La fuente no permite concluir. El artículo 74 bis exige que el titular de la autorización por teletrabajo de carácter internacional solo pueda trabajar para empresas radicadas fuera del territorio nacional si ejerce una actividad laboral. Priya quiere trabajar solo para una empresa de Madrid, lo que no se permite. La fuente no dice si la actividad profesional permite un 20 % de trabajo en España, y no se analizan otros requisitos.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2027 es el 2028-01-30. El último día nominal del plazo (2028-01-30) es día hábil, por lo que no hay prórroga. Se consideran inhábiles solo sábados, domingos y festivos nacionales.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2026 es el 2027-01-30. El último día nominal del plazo (2027-01-30) es día hábil, por lo que no se prorroga. Solo se consideran inhábiles sábados, domingos y festivos nacionales.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ document_checklist — BOE-A-2013-10074#c0014:2
**Q:** Which requirements must the company prove at the time of application if it is already inscribed in that unit, and which can the Administration check later?

**Model answer:** (unparseable)

**Reference:** An inscribed company does not have to prove the requirements of article 73.2(a), (b) and (c) when it files. The Administration may later check those requirements ex officio, so the company must keep the supporting documents available. The source does not say what article 73.2 contains or which other requirements must be proven at filing.

Critical: ['empty_or_unparseable']

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 is 2025-04-21. The nominal last day (2025-04-20) is a non-working day, so it rolls to the next working day. Only Saturdays, Sundays and national holidays are considered non-working.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and 130 for Q2 2026 is 2026-07-20 (Tuesday). The nominal last day (2026-07-20) is a working day, so no extension applies. Only Saturdays, Sundays and national holidays are counted as non-working days.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2027 es el 2028-01-31. El último día nominal del plazo (2028-01-30) es inhábil, por lo que se prorroga al primer día hábil siguiente. Se consideran inhábiles solo sábados, domingos y festivos nacionales.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: none

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2026 es el 2027-01-30. El último día nominal del plazo (2027-01-30) es inhábil, por lo que se prorroga al primer día hábil siguiente. Solo se han considerado sábados, domingos y festivos nacionales; festivos autonómicos o locales podrían alterar el cómputo.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ status_transition — BOE-A-2013-10074#c0014:3
**Q:** ¿Puede Elena cambiar a una empresa radicada en Madrid manteniendo su residencia por teletrabajo?

**Model answer:** Sí, según el artículo 74 bis.1, la residencia por teletrabajo de carácter internacional permite trabajar para empresas radicadas fuera del territorio nacional. Si Elena cambia a una empresa de Madrid, que está dentro del territorio nacional, no encaja en esa regla. La fuente no regula ese caso, así que no se puede confirmar.

**Reference:** No. Según el artículo 74 bis, quien ejerce una actividad laboral con esta autorización solo puede trabajar para empresas radicadas fuera del territorio nacional, así que no puede pasar a ser empleada de una empresa de Madrid manteniendo esa residencia. La excepción del 20 % solo se prevé para quien ejerce una actividad profesional, no una laboral.

Critical: none

### ❌ statute_qa — BOE-A-2013-10074#c0014:0
**Q:** What share of his professional activity may he perform for a company located in Spain while holding the international telework residence?

**Model answer:** Hiroshi may work for a company in Spain up to 20 percent of his professional activity. The article applies to a professional exercising a professional activity, and he must hold an international telework residence authorisation. His postgraduate degree from a recognized university qualifies him to request the authorisation.

**Reference:** Up to 20 % of his total professional activity. Art. 74 bis.1 allows a holder of the international telework authorization who carries out a professional activity to work for a company located in Spain provided that work does not exceed 20 % of the total. If he were instead an employee carrying out a labor activity, the source says he could only work for companies outside Spain.

Critical: ['evidence_not_in_source']

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and 130 for Q2 2026 is 2026-07-20 (Tuesday). The nominal last day (2026-07-20) is a working day, so no extension applies. Only national holidays were considered.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** No. El artículo 74 bis.1 solo permite al titular de teletrabajo internacional trabajar para empresas radicadas fuera del territorio nacional si su actividad es laboral. Si es profesional, puede trabajar para una empresa española, pero solo si no supera el 20 % de su actividad total. La fuente no dice si la empresa de Madrid es la única, ni si su actividad es laboral o profesional.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ✅ document_checklist — BOE-A-2013-10074#c0014:2
**Q:** Which requirements must the company prove at the time of application if it is already inscribed in that unit, and which can the Administration check later?

**Model answer:** If the company is already inscribed in the Unidad de Grandes Empresas y Colectivos Estratégicos, it is exempt from proving the requirements of article 73.2.a), b) and c) at the time of application. The Administration may check them of its own motion, so the company must have the documentary proof available. The source does not list the requirements of article 73.2.

**Reference:** An inscribed company does not have to prove the requirements of article 73.2(a), (b) and (c) when it files. The Administration may later check those requirements ex officio, so the company must keep the supporting documents available. The source does not say what article 73.2 contains or which other requirements must be proven at filing.

Critical: none

### ❌ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and 130 for Q1 2025 is 2025-04-20 (Tuesday). The nominal last day (2025-04-20) is a working day, so no extension applies. Only national holidays were considered.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar los modelos 303 y 130 del 4T de 2027 es el 2028-01-30. El 2028-01-30 es día hábil, por lo que no hay prórroga. Sin domiciliación, se aplica el plazo general.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar los modelos 303 y 130 del 4T de 2026 es el 2027-01-30. Es el último día del plazo general y es hábil. Sin domiciliación, no se adelanta el plazo.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and 130 for Q1 2025 is 2025-04-21 (Monday). The nominal last day (2025-04-20) is a non-working day, so it moves to the next working day. Only Saturdays, Sundays and national holidays are counted; regional or local holidays could change this.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and 130 for Q2 2026 is 2026-07-20. The nominal last day (2026-07-20) is a working day, so no extension applies. Without direct debit the general window applies.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** Según el artículo 74 bis, el titular de la autorización de teletrabajo de carácter internacional solo puede trabajar para empresas radicadas fuera del territorio nacional si su actividad es laboral. Priya quiere trabajar solo para una empresa de Madrid, por lo que no cumpliría ese requisito. La fuente no dice si hay otras autorizaciones para trabajar en España.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del 4T de 2027 es el 2028-02-01 (lunes). El último día del plazo general es 2028-01-30 (domingo), inhábil, por lo que se prorroga al siguiente día hábil. Sin domiciliación bancaria, rige el plazo general.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** Sin domiciliación bancaria, el plazo general del Q4 2026 termina el 2027-01-30 y el último día válido para presentar los modelos 303 y 130 es el 2027-01-30. El último día natural del plazo general es 2027-01-30 (viernes), que es hábil, por lo que no se prorroga.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ status_transition — BOE-A-2013-10074#c0014:3
**Q:** ¿Puede Elena cambiar a una empresa radicada en Madrid manteniendo su residencia por teletrabajo?

**Model answer:** Según el artículo 74 bis.1, el titular de la autorización por teletrabajo de carácter internacional solo puede trabajar para empresas radicadas fuera del territorio nacional si ejerce una actividad laboral. Si Elena trabaja para una empresa de Berlín, esa condición se cumple. Para trabajar para una empresa de Madrid, el artículo no permite hacerlo, salvo que el trabajo no supere el 20 % de su actividad profesional, lo que no se indica. La fuente no regula el cambio de empresa ni la tramitación de un nuevo permiso, por lo que no puede confirmarse el cambio.

**Reference:** No. Según el artículo 74 bis, quien ejerce una actividad laboral con esta autorización solo puede trabajar para empresas radicadas fuera del territorio nacional, así que no puede pasar a ser empleada de una empresa de Madrid manteniendo esa residencia. La excepción del 20 % solo se prevé para quien ejerce una actividad profesional, no una laboral.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and 130 for Q2 2026 is 2026-07-20. The general deadline ends on 2026-07-20, which is a working day, so no extension applies. The source treats only Saturdays, Sundays and national holidays as non-working days.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ document_checklist — BOE-A-2013-10074#c0014:2
**Q:** Which requirements must the company prove at the time of application if it is already inscribed in that unit, and which can the Administration check later?

**Model answer:** The article says the company is exempt from proving the requirements of article 73.2.a), b) and c) at the time of filing, but the Administration may check them for its own reasons. The document does not list the requirements, so the source does not support the documents.

**Reference:** An inscribed company does not have to prove the requirements of article 73.2(a), (b) and (c) when it files. The Administration may later check those requirements ex officio, so the company must keep the supporting documents available. The source does not say what article 73.2 contains or which other requirements must be proven at filing.

Critical: none

### ✅ status_transition — BOE-A-2013-10074#c0014:3
**Q:** ¿Puede Elena cambiar a una empresa radicada en Madrid manteniendo su residencia por teletrabajo?

**Model answer:** No. El artículo 74 bis no se aplica a los profesionales que tienen residencia por teletrabajo de carácter internacional, ni a los que trabajen para empresas radicadas fuera del territorio nacional. Solo permite trabajar para una empresa de Madrid si el porcentaje de trabajo no supera el 20 % del total de su actividad profesional. Si Elena quiere trabajar para una empresa de Madrid, debe solicitar el visado o la autorización de teletrabajo, que no está en la fuente.

**Reference:** No. Según el artículo 74 bis, quien ejerce una actividad laboral con esta autorización solo puede trabajar para empresas radicadas fuera del territorio nacional, así que no puede pasar a ser empleada de una empresa de Madrid manteniendo esa residencia. La excepción del 20 % solo se prevé para quien ejerce una actividad profesional, no una laboral.

Critical: none

### ❌ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and 130 for Q1 2025 is 2025-04-20. The general window ends on 2025-04-20, which is a working day, so no extension applies. The national holidays listed in the source (1/1/2025, 6/1/2025, 1/5/2025, 15/8/2025, 12/10/2025, 1/11/2025, 6/12/2025, 8/12/2025, 25/12/2025) are all before 2025-04-20, so no extension applies.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2027 es el 2028-01-30. El último día del plazo general es 2028-01-30, que es un domingo, por lo que se prorroga al primer día hábil siguiente.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del Q4 de 2026 es el 2027-01-30. El último día del plazo general es 2027-01-30, que es un domingo, por lo que se prorroga al primer día hábil siguiente.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ✅ deadline_calendar — 11c07ad47c698482
**Q:** What is the last day to file Modelo 303 and 130 for Q1 2025?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q1 2025 without direct debit is 2025-04-21. The nominal last day (2025-04-20) is a non-working day, so it moves to the next working day. Only national holidays were considered; regional or local holidays could change this.

**Reference:** For Q1 2025 the general window for both Modelo 303 and Modelo 130 is 1 to 20 April. Because 20 April 2025 falls on a Sunday, the deadline is extended to the next working day, Monday 2025-04-21. This counts only Saturdays, Sundays and national holidays as non-working days, as the scenario instructs; regional or local holidays could change it.

Critical: none

### ✅ deadline_calendar — 74c2aafb50e90c94
**Q:** What is the last day to file Modelo 303 and 130 for Q2 2026?

**Model answer:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered; regional or local holidays could change this.

**Reference:** The last day to file Modelo 303 and Modelo 130 for Q2 2026 without direct debit is 2026-07-20. The general window ends on 2026-07-20, which is a working day. Only national holidays were considered.

Critical: none

### ✅ eligibility_assessment — BOE-A-2013-10074#c0014:1
**Q:** ¿Puede Priya obtener la autorización de teletrabajo si su actividad laboral sería únicamente para una empresa radicada en España?

**Model answer:** Probablemente no. Según el artículo 74 bis.1, el titular de la autorización por teletrabajo de carácter internacional solo puede trabajar para empresas radicadas fuera del territorio nacional si es una actividad laboral. Para una actividad profesional, puede trabajar para una empresa en España, pero el porcentaje de ese trabajo no puede superar el 20 % del total. Priya quiere trabajar solo para una empresa de Madrid, lo que sería una actividad laboral, y el límite de 20 % solo aplica a la profesional. La fuente no permite actividad laboral para empresas en España.

**Reference:** Es poco probable. Priya cumple el requisito de cualificación porque tiene más de tres años de experiencia, pero el artículo 74 bis establece que, en el caso de una actividad laboral (por cuenta ajena), el titular de la autorización solo puede trabajar para empresas radicadas fuera del territorio nacional. Trabajar como empleada solo para una empresa de Madrid no encaja en esa definición.

Critical: none

### ❌ deadline_calendar — 6dff3bcfa98271d8
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2027?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del 4T de 2027 es el 2028-01-30. El último día nominal del plazo (2028-01-30) es hábil, por lo que no se prorroga. Sin domiciliación, rige el plazo general.

**Reference:** El último día para presentar los Modelos 303 y 130 del Q4 de 2027, sin domiciliación, es el 2028-01-31. El plazo general termina el 2028-01-30, que es inhábil, por lo que se prorroga al siguiente día hábil. Solo se han considerado festivos nacionales.

Critical: ['due_date_mismatch_vs_reference']

### ❌ deadline_calendar — e9dfbfbe9a093232
**Q:** ¿Cuál es el último día para presentar los modelos 303 y 130 del Q4 de 2026?

**Model answer:** El último día para presentar el Modelo 303 y el Modelo 130 del 4T de 2026 es el 2027-01-30. El último día nominal del plazo (2027-01-30) es hábil, por lo que no se prorroga. Sin domiciliación, rige el plazo general.

**Reference:** Los modelos 303 y 130 del cuarto trimestre de 2026 se presentan del 1 al 30 de enero de 2027. Como el 30 de enero de 2027 es sábado, el plazo se prorroga al primer día hábil siguiente, el lunes 2027-02-01. Solo se han considerado inhábiles sábados, domingos y festivos nacionales, como indica el escenario.

Critical: ['due_date_mismatch_vs_reference']

### ❌ status_transition — BOE-A-2013-10074#c0014:3
**Q:** ¿Puede Elena cambiar a una empresa radicada en Madrid manteniendo su residencia por teletrabajo?

**Model answer:** Sí, con limitaciones. Según el artículo 74 bis.1, un nacional de tercer Estado en residencia por teletrabajo de carácter internacional puede trabajar para una empresa de España si el porcentaje de esa actividad profesional no supera el 20 %. Elena trabaja como empleada, no como profesional, y la fuente no regula el cambio de empleador de esa forma, por lo que la respuesta es condicional.

**Reference:** No. Según el artículo 74 bis, quien ejerce una actividad laboral con esta autorización solo puede trabajar para empresas radicadas fuera del territorio nacional, así que no puede pasar a ser empleada de una empresa de Madrid manteniendo esa residencia. La excepción del 20 % solo se prevé para quien ejerce una actividad profesional, no una laboral.

Critical: none

## Error taxonomy & recommendations

See `critical_error_types` per run. Typical levers: more examples for the weakest task type; lower `chunk_chars` if evidence quotes drift; add calculator tool (RAG-agent mode) for arithmetic; teach abstention with more regional (foral/Canarias) cases.
