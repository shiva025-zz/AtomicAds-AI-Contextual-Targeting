# Change log

## Final assignment audit - 2026-12-13

- Created authoritative run `atomicads-20261213T070034Z-b727dbf2` from the three original CSV inputs. All three input SHA-256 hashes matched the pre-run values; no source CSV or assignment PDF was modified.
- Scored 10,000 matched and 10,000 missed URLs. Output schemas, integer score ranges, reasons, provenance, input order and longest matching targets passed the validator.
- Selected 10 uncertain URLs for research: four successful page-content scores replayed cached response bodies, five robots-gated skips and one HTTP 403 failure. The crawler issued 16 HTTP requests, including robots retrievals. The run cache snapshot and policy metadata are included in the private submission archive.
- Tightened Remove recommendations to block targets that still contain unresolved, failed or review-band pages. The zillow.com audit showed 84.52% of sampled traffic below 40, but 21 URLs remained in the review band, so no Remove was proposed. No missed URL cleared the Add threshold; the final recommendations CSV therefore contains its header and zero rows.
- Corrected replacement Add traffic counts to use matched-log evidence. The output validator now checks recommendation action, scope counts, target-list presence, duplicate proposals and supporting source-log evidence.
- Made the dashboard load the saved authoritative run only after verifying every manifest-indexed artifact. Added persistent approval-through-restart UI coverage and an accurate empty-recommendation message. Added the Streamlit theme configuration to packaged files.
- Rewrote the run-specific technical submission and visually inspected the PDF. It is one page, with measured sample results, cost assumptions, limitations and no unsupported precision/recall claims.
- Offline reproducibility runs in separate temporary folders produced byte-identical scored-match, scored-miss and recommendation CSVs. Time-, run-ID- and measurement-bearing reports differ as expected.
- Complete automated suite: 90 passed on Python 3.11.16 and 90 passed on Python 3.12.16. Dashboard tests also verify graceful display when the GitHub checkout omits its private crawl-cache snapshot, while rejecting a present but hash-corrupt cache. A fresh Python 3.11 environment installed only `requirements.txt` and successfully ran the offline CLI pipeline.

The agent workflow is deterministic Python orchestration, not an LLM or trained model. No reviewed relevance labels were supplied, and precision, recall, F1, model calibration and production-scale performance remain unmeasured. The cost report is an assumption-based estimate, not an invoice or production benchmark. The small live crawl sample and mocked policy tests do not prove universal crawler compliance.
