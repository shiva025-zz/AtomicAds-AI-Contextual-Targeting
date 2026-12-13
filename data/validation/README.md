# Manual relevance validation

Copy `labels_template.csv` to a private working file and add URLs that a human has reviewed against the assignment's US homebuilder brief.

- `url`: exact URL from either input log.
- `true_relevant`: `1` if relevant for the campaign, otherwise `0`.
- `reviewer`: reviewer identifier or name.
- `confidence`: optional human confidence note (for example `high`, `medium`, `low`).
- `notes`: short rationale, including geography and keyword traps where relevant.

Do not prefill labels from the model. Keep review labels separate from the original input CSVs. The template is blank by design; the project currently has no human-labeled validation set, so it cannot report measured precision, recall, or F1.
