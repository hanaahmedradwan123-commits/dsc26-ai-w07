# Drift report

Comparison of `data/reference.csv` and `data/current.csv` with `drift_report` (threshold 0.2).

| column | PSI | missing (ref) | missing (current) | drifted |
|---|---|---|---|---|
| weeks_of_cover | 1.2173 | 0.0000 | 0.0000 | Yes |
| supplier_lead_time_days | 3.3172 | 0.0000 | 0.0000 | Yes |
| orders_last_4w | 0.0037 | 0.0000 | 0.0000 | No |
| supplier_fill_rate | 3.7145 | 0.0310 | 0.1567 | Yes |
| therapeutic_class | 0.0023 | 0.0000 | 0.0000 | No |

Dr. Mona, weeks of cover fell from an average of 7.95 to 4.96 weeks, indicating less stock buffer across branches. Supplier lead times increased from 14.00 to 25.89 days while supplier fill rates declined from 0.918 to 0.740, consistent with a supply disruption. Fill-rate missingness also rose from 3.1% to 15.7%, so the reliability of this input needs attention. Orders over the last four weeks and therapeutic class showed very little population change, suggesting the main shift is in supply conditions rather than product mix or order volume. The service should flag these drifting features for monitoring and model review, keep redacting notes, and continue using its transparent rule-based fallback whenever a request falls outside trained ranges or the model cannot give a valid prediction.
