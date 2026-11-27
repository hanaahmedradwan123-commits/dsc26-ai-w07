# AI usage

## Tools I used, and for what

I used ChatGPT to help implement the PSI calculations, Egyptian PII detection and redaction, FastAPI service, and the drift report. I used `uv run pytest` to check the public tests and small targeted examples to check additional formats and boundaries.

## The PII cases my AI-written regex missed at first, and how I found them

The simple first idea of matching ASCII digit runs would miss Arabic-Indic and Persian digits, and a loose 14-digit pattern would accept impossible dates. Re-reading the spec made these gaps clear, so I translated all three digit scripts while preserving character offsets, checked dates with Python's calendar-aware `date` constructor, and added strict numeric boundaries. For phones I also accounted for spaces and dashes between individual digits and checked that the optional prefixes are part of the redacted match.

## One sentence on what my service does when the model is down, written for a pharmacist

If the prediction model is unavailable or gives an unreliable answer, you will still receive a shortage-risk estimate from the pharmacy's established rules, clearly marked as a fallback.
