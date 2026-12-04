# RawFeat staged run: 100000/100000
Started: `2026-12-02T17:03:43.660801+00:00`

Raw data: scalars.jsonl, diagnostics/step_*/per_view.jsonl and per_pair.jsonl, validation/step_*/per_pair.jsonl.
A has no matching/geometry loss; missing values remain null. Best selection requires the full256 protocol, with geometry selected only in C.

|Phase|Updates|Mean seconds/update|First total|Last total|
|---|---:|---:|---:|---:|
|A|25000|0.667|5.92677|0.83369|
|B|7000|0.727|5.68959|1.93872|
|C|68000|1.142|1.73742|1.31773|

Last diagnostic: phase C, sources 256; teacher1px=0.4664682766766418.
Last automatic geometry: 1536 pairs; full_protocol=True; H-AUC@5=0.813099; paired baseline=0.7505669645674061.

|Bucket|H-AUC@1|H-AUC@3|H-AUC@5|Failures|
|---|---:|---:|---:|---:|
|clean|0.628616|0.868890|0.920730|0|
|1|0.568106|0.842512|0.903458|0|
|4|0.510229|0.817000|0.887075|0|
|16|0.386378|0.739315|0.834967|0|
|64|0.224933|0.611647|0.742777|0|
|100|0.173103|0.560540|0.697220|0|

Best/last comparison is stored with per-noise detector/geometry and the paired baseline in summary.json. Missing full-protocol best checkpoints remain null, including smoke subset selection.
100000-update compute estimate: 88367.8074240441 seconds; validation/saving costs are listed in summary.json. This is an estimate, not a timing guarantee.
Use all per-step and per-noise records to interpret gray/geometry; a short smoke score does not establish the stage allocation or gray10 as optimal.
