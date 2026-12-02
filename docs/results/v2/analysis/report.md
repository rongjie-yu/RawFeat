# RawFeat staged run: 100000/100000
Started: `2026-11-30T09:11:27.036892+00:00`

Raw data: scalars.jsonl, diagnostics/step_*/per_view.jsonl and per_pair.jsonl, validation/step_*/per_pair.jsonl.
A has no matching/geometry loss; missing values remain null. Best selection requires the full256 protocol, with geometry selected only in C.

|Phase|Updates|Mean seconds/update|First total|Last total|
|---|---:|---:|---:|---:|
|A|50000|0.587|6.82962|0.67771|
|B|5000|0.833|0.66597|1.32844|
|C|45000|0.741|1.68290|1.10354|

Last diagnostic: phase C, sources 256; teacher1px=0.46283914452396857.
Last automatic geometry: 1536 pairs; full_protocol=True; H-AUC@5=0.667621; paired baseline=0.6507688286958728.

|Bucket|H-AUC@1|H-AUC@3|H-AUC@5|Failures|
|---|---:|---:|---:|---:|
|clean|0.515812|0.818454|0.888299|0|
|1|0.392072|0.745251|0.843875|0|
|4|0.304999|0.692512|0.807859|0|
|16|0.184854|0.539618|0.690478|0|
|64|0.083598|0.359496|0.525956|0|
|100|0.040333|0.275041|0.469939|0|

Best/last comparison is stored with per-noise detector/geometry and the paired baseline in summary.json. Missing full-protocol best checkpoints remain null, including smoke subset selection.
100000-update compute estimate: 66849.64977170061 seconds; validation/saving costs are listed in summary.json. This is an estimate, not a timing guarantee.
Use all per-step and per-noise records to interpret gray/geometry; a short smoke score does not establish the stage allocation or gray10 as optimal.
