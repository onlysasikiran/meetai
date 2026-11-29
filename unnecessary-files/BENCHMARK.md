# MeetAI benchmark protocol

The steps below record the original phase runs. Use the matching checkout from the [archive index](README.md) when repeating them.

## What is being measured

One English transcript per index. All neural inference runs in one local CPU process. Phase 1 tunes the standard RAG. Phase 3 compares it with the frozen linked RAG on disjoint held-out meetings. Both use the same six metrics.

| Split | ELITR-Bench | QMSum | MeetAI-Stress | MeetingBank |
| --- | --- | --- | --- | --- |
| Tune | English dev 001 and 003, 8 factual questions | Train Bed004 and ES2002a, 5 topic questions | Scenarios 0 and 1, 10 questions | — |
| Checkpoint | English dev 002 and 004, 8 factual questions | Validation Bed002 and Bmr005, 4 topic questions | Scenarios 2 and 3, 10 questions | First and longest-by-word-count validation agenda segments |
| Phase 3 held-out | Official English test2 meetings 001–003, questions 1–2 (6) | Official test Bed003, Bmr006 and ES2004a, first specific query each (3) | Seeds 81037 and 24911, five questions each (10) | First and longest-by-word-count test segments, ingestion only |

The question roster, reference outlines and evidence groups live in [bench/data.py](../bench/data.py). The synthetic generator records the source of each true fact independently of retrieval. MeetingBank supplies operational measurements and one ungraded summary. Each real QA dataset uses upstream human answers. ELITR source IDs count original transcript lines with inherited speaker identity. QMSum source IDs are the upstream utterance index plus one. Long utterances retain an ID for each fragment, for example T66.2. Some QMSum official spans omit material present elsewhere in the transcript. The checkpoint also stores recall over the entire official span as a separate diagnostic.

## Phase 1 tuning and measurement

1. Fit on six tuning transcripts. Try two child sizes, two parent sizes, two retrieval depths and three evidence budgets. Indexes and reranker scores are reused within the sweep. The model never sees gold text. Two unanswerable questions have no gold evidence and are excluded from retrieval tuning.
2. Average evidence-group recall within each dataset, then give the three datasets equal weight. Select the smallest budget within two percentage points of the best result. The remaining tie-breakers are specified in [the protocol](../configs/protocol.json). Freeze the winning settings before generating checkpoint answers.
3. Start the CPU models, create an empty SQLite database, and measure parsing, canonical token counting, chunking, embedding, sparse/vector index construction and persistence for each transcript. Time model startup separately.
4. Run two inference passes per checkpoint question, reversing the order on the second pass. Clear the answer cache between passes and reset the generator KV prefix for each miss. Require identical validated claims and delivered IDs. Replay each question five more times against the populated answer cache. Elapsed time covers the in-process request through the validated result, including a cache write on misses.
5. Inspect the returned statements against the upstream answer and original transcript. Store one row per atomic factual assertion. Score the exact predictions by digest so later output changes require a fresh review. Machine checks verify exact answers where applicable, citations and evidence budgets. The qualitative judgements were made by ChatGPT Work. A second human annotation is outstanding.
6. Report each dataset separately. Re-run retrieval with 2,048, 4,096 and 8,192 evidence-token ceilings and the frozen candidate count. This diagnostic measures delivered evidence only. Larger ceilings can leave room unused when the nominated passages already fit.

## The six primary metrics

| Metric | Calculation and interpretation |
| --- | --- |
| Answer correctness ↑ | Per-question factual-unit F1 = 2 × distinct matched reference units / (predicted atomic facts + reference units). Exact short answers score 1. For an unanswerable question, score 1 for abstention. Source-supported extra details can lower reference F1. Report the macro mean over questions. |
| Evidence recall ↑ | Fraction of required evidence groups delivered to the generator within its token budget, macro-averaged over eligible questions. A group can have alternative sufficient sets. All source turns in one alternative must be present. Split turns count when every fragment is present. The frozen curated alternatives can miss other valid supporting passages. |
| Unsupported claim rate ↓ | Total fabricated, contradicted or contextually obsolete asserted facts / all released factual assertions. Check against the full transcript. A fact can be supported while its specific citation is inadequate. Citation support and answer coverage are reported separately. Zero claims gives an undefined rate. |
| P95 query latency ↓ | Nearest-rank 95th percentile of wall time. Cold means loaded models, initialized index and an answer-cache miss. Warm means an exact answer-cache hit. Process startup is separately timed. P50 and first-pass component timings are also recorded. |
| Ingestion throughput ↑ | Sum of actual Qwen tokenizer counts for the normalized source texts / sum of fresh ingestion wall times, in tokens/s. Each freshly built index is written to SQLite. Dataset download, dataset-to-transcript conversion and one-time model loading are outside the clock. |
| Peak RAM ↓ | Linux process high-water RSS in MiB over the entire benchmark. Generation and both ONNX sessions share this process. The value includes model pages and the context cache. It is a workload-wide peak. |

### Claim review

In [claim_review.json](results/claim_review.json) an atom is an array of four integers. They give the output line number, matched reference unit (zero for an extra or erroneous fact), support anywhere in the source (0/1), and support in the cited fragment(s) (0/1). Split independently checkable statements. Ignore fillers, greetings, incomplete sentence tails and markup. A named person put forward as the answer counts as an assertion. Use the ordered reference outlines from the adapters. An ELITR short answer is one unit. Credit each gold unit once. A source-true extra remains in the precision denominator. Count a wrong current owner against support even if that person once owned the task.

The scorer rejects missing reviews, changed digests, and unchecked output lines. Reproduction writes the full original questions, references, accepted and rejected output, and cited evidence into the local predictions directory. The published traces carry IDs, model-token counts and fingerprints so the upstream protected question archive stays intact.

## Reproduce Phase 1

The verified environment used 64-bit Linux and CPython 3.12. Native compilation needs GCC, G++, GNU Make or Ninja, and a Python installation with venv support. Setup downloads the pinned research data and model files. The query, tune, score and benchmark commands then work offline.

~~~bash
bash scripts/setup.sh
bash scripts/reproduce.sh
~~~

A fresh replay writes to .work/replay and a tuning rerun writes to .work/retune. The frozen files stay in configs and results. The recorded results can also be rescored without rerunning the LLM.

~~~bash
.venv/bin/python -m bench.score
~~~

## Phase 3 comparison

The comparison covers 19 questions on eight meetings. Seventeen have gold evidence and eleven are complex (temporal, multi-hop or topic summary). Two additional real MeetingBank agenda segments exercise indexing. Development uses only the original tuning meetings. Source checksums, held-out rosters, scoring units and model settings were committed before the comparison. [Split and selection rules](../configs/phase3-protocol.json) · [Freeze record](../configs/phase3-freeze.json)

- **Selection.** Compare four versions of the Phase 2 retriever on the 23 development questions. Pick a full-architecture version within two percentage points of the best equal-dataset-mean recall, then minimize delivered tokens. Compare the selected version with the flat baseline, the cumulative stages and six one-component removals. The four-question generation probe tests the qualitative effect of changing retrieval. It reuses a generation only for the same question and identical evidence text.
- **Primary comparison.** Each meeting runs both systems consecutively on one hosted CPU runner, baseline first. The model files, six-thread setting, greedy generation, prompt, 4,096-token model window, 120-token output ceiling and 1,024-token evidence limit match. Each system builds its own fresh index and loads its models before timing queries. Each question has two independent cache misses and five exact hits. The second cold pass reverses the question order. Stage profiles come from the first pass. The corpus-wide throughput divides total tokens by summed index-build time. Peak RAM is the largest observed single-process high-water mark. A standalone AMD baseline predates this comparison.
- **Scoring.** Review distinct outputs by shuffled question/output fingerprints with system labels hidden. Mark each released atomic assertion for reference coverage, full-source support and support in its specific citation. Use the same rubric on the unfiltered output captured from the same generation. A correct abstention scores 1 on an unanswerable question. An abstention scores 0 on an answerable question. Report answered counts with unsupported claims. A single ChatGPT Work reviewer supplied the judgments. In Phase 3, a reviewed line consisting solely of an incomplete interjection has an explicit entry in `ignored_lines` with a reason. The scorer excludes that line from factual counts and still requires an annotation for every other released line. A citation for an answer that depends on an alias requires the link connecting that alias with the project in the question.
- **Uncertainty.** Resample whole meetings with replacement within each dataset, pairing the systems. Report 2.5th and 97.5th percentiles over 5,000 draws. This describes variability within the small selected roster. The fixed order and variation between hosted machines limit timing generalization.
- **Budget and scale.** The 2,048/4,096/8,192-token sweeps rerun retrieval with the same candidate limits. They measure recall and delivered tokens. The primary generator uses the original budget. Stress runs build complete indexes at 5k, 20k, 50k, 100k, 250k and 500k measured source tokens plus one separate 20,000-turn meeting. Both systems answer an owner/deadline question and a distant alias/gate question on every input. The 20k-token input is also encoded as Markdown and text-layer PDF. Each parser must return the same speaker turns, evidence IDs and answer as TXT. [Scale harness](../bench/phase3_scale.py)

## Resume or rescore Phase 3

Use the original Phase 3 checkpoint for these commands. [Phase 3 release](https://github.com/onlysasikiran/meetai/tree/0c6a8b8165c247495085fa77a132fe81d28b3f6e)

The dedicated [checkpoint folder](results/phase3/checkpoints) contains the measurements from each completed batch. A restart checks its manifest before scheduling work. The [hosted workflow](../.github/workflows/phase3.yml) publishes each finished batch to the benchmark branch. Its artifacts supply a second recovery path. Only newly generated or changed answers need fresh review. The private key is needed only to inspect the archived source material.

~~~bash
python3 -m bench.phase3_checkpoint --pending
.venv/bin/python -m bench.phase3_checkpoint --gather .work/phase3
.venv/bin/python -m bench.phase3_score --dir .work/phase3
.venv/bin/python -m bench.phase3_verify --dir .work/phase3
~~~

For a new independent execution, install the pinned dependencies with `bash scripts/setup.sh`, then use `bash scripts/reproduce_phase3.sh`. The runner writes fresh outputs into `.work/phase3`. If reviewed answer hashes change, inspect the blinded packet and provide the new labels before scoring. [Claim rubric](#claim-review) · [Checkpoint recovery commands](results/phase3/checkpoints/README.md)

## Phase 4 final comparison

Phase 4 uses a new disjoint roster of 35 questions and repeats the 19 Phase 3 questions as a regression set. The fresh roster includes 15 ELITR questions, five QMSum topic questions and 15 synthetic questions from three new meetings. Review support uses the original transcript. The evaluation records disagreements between the upstream reference and transcript in the protocol. [Roster and adjudications](../configs/phase4-protocol.json) · [Gold evidence IDs](../configs/phase4-gold.json)

Each paired batch reads the same original text, uses identical pinned CPU models, and caps generator evidence at 1,024 tokens. Each system uses at most one generation per question. An explicit cited answer can skip generation. Each primary query is measured on one cold request and five exact cache replays. Batch order derives from the batch hash. Per-batch RAM is peak resident memory for one process. Ingestion reports token counts divided by total build times and includes the two MeetingBank segments. Timing is a matched comparison on hosted CPUs.

Evidence recall is checked against the complete source-turn groups. An attendance question uses one source group per named participant. A silent or unidentified attendee may be absent from the transcript evidence. The real subset excluding attendance is published alongside overall quality. Citation support requires the cited evidence to establish a claim, including its alias relation when applicable.

The held-out questions and evidence stayed fixed after the configuration freeze. A reviewer assessed the outputs by answer fingerprint with system labels hidden. The scoreboard uses meeting-cluster bootstrap intervals. Synthetic transcripts are reproducible fixtures. Their templated patterns are evaluated separately from the real meetings. [Freeze](../configs/phase4-freeze.json) · [Scorer](../bench/phase4_score.py)

```bash
python -m bench.phase4 --pending
.venv/bin/python -m bench.phase4_score
```

To reproduce a batch, run setup and use `.venv/bin/python -m bench.phase4 --batch BATCH_NAME`. The command skips an intact batch. A new answer fingerprint requires an updated review. Source transcripts and unredacted model predictions stay in the encrypted review packet. Phase 3 scripts and inputs can be replayed from its original checkpoint commit. [Phase 4 checkpoints](results/phase4/checkpoints) · [Phase 3 checkpoint](https://github.com/onlysasikiran/meetai/tree/0c6a8b8165c247495085fa77a132fe81d28b3f6e)

### Shipped release after the audit

The initial candidate comparison above and its 29 pairs retain the original Phase 4 configuration. The final interface uses the same scoped route and the standard RAG prompt, evidence and answer parser for open questions. The audit intercepts both calls on the 15 open-question comparison cases. For the follow-up, use four new QMSum test meetings, Bed016, Bro019, TS3004a and education_4, plus two controlled scenarios. The frozen plan records the five questions per controlled meeting. Both systems ran separately and sequentially on one hosted AMD CPU with six threads. The comparison reports fresh misses and five exact replays per question. [Release freeze](configs/phase4-release-freeze.json) · [Release measurements](results/phase4/release)

The audit and fresh condition can be replayed in an isolated checkout. Hydrate the four checked source files and install the same pinned models. The scorer requires reviews for newly generated answer fingerprints.

```bash
.venv/bin/python -m bench.phase4_release --hydrate
.venv/bin/python -m bench.phase4_release --audit-open
.venv/bin/python -m bench.phase4_release --system baseline
.venv/bin/python -m bench.phase4_release --system meetai
.venv/bin/python -m bench.phase4_release --score
```
