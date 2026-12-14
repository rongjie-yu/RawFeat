# RawFeat staged run: 100000/100000
Started: `2026-12-12T20:29:07.080749+00:00`

Raw data: scalars.jsonl, diagnostics/step_*/per_view.jsonl and per_pair.jsonl, validation/step_*/per_pair.jsonl.
A has no matching/geometry loss; missing values remain null. Best selection requires the full256 protocol, with geometry selected only in C.

|Phase|Updates|Mean seconds/update|First total|Last total|
|---|---:|---:|---:|---:|
|A|25000|0.392|5.96460|0.83740|
|B|7000|0.476|5.45186|1.84735|
|C|68000|0.874|1.72485|1.25546|

Last diagnostic: phase C, sources 256; teacher1px=0.40728610935075266.
Last automatic geometry: 1536 pairs; full_protocol=True; H-AUC@5=0.737917; paired baseline=None.

|Bucket|H-AUC@1|H-AUC@3|H-AUC@5|Failures|
|---|---:|---:|---:|---:|
|clean|0.508510|0.823072|0.892281|0|
|1|0.450665|0.791782|0.874909|0|
|4|0.385632|0.758850|0.851672|0|
|16|0.270826|0.670624|0.790383|0|
|64|0.112007|0.471566|0.627350|0|
|100|0.087403|0.390815|0.545273|0|

Best/last comparison is stored with per-noise detector/geometry and the paired baseline in summary.json. Missing full-protocol best checkpoints remain null, including smoke subset selection.
100000-update compute estimate: 61296.367150251135 seconds; validation/saving costs are listed in summary.json. This is an estimate, not a timing guarantee.
Use all per-step and per-noise records to interpret gray/geometry; a short smoke score does not establish the stage allocation or gray10 as optimal.
