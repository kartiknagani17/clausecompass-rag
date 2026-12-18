# Evaluation results (2026-12-18T12:24:23)

Embeddings `text-embedding-3-small`, chat `gpt-4.1-mini`, recursive chunks 700/100, 96 labelled lookup questions over 12 contracts.

## Retrieval

| Config | Hit@1 | Hit@5 | MRR | VendorPrecision@5 |
|---|---|---|---|---|
| A. baseline | 4.2% | 29.2% | 0.116 | 28.5% |
| B. + context headers | 87.5% | 100.0% | 0.938 | 99.6% |
| C. + vendor filter (shipped) | 87.5% | 100.0% | 0.938 | 100.0% |

## End-to-end answers (config C)

| Question set | Accuracy | n |
|---|---|---|
| lookup | 100.0% | 96 |
| unanswerable | 100.0% | 4 |
| compare | 100.0% | 7 |
