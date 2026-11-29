# Earlier topic and scale benchmark

| File | Contents |
| --- | --- |
| [scores.json](../../../results/reference/enhancements/scores.json) | Ten paired QMSum topic questions and 18 paired controlled decision questions |
| [topic baseline](topic-baseline.json) and [topic MeetAI](topic-meetai.json) | Ingestion and per-question CPU, wall time, model token usage, evidence IDs and answer digests |
| [scale baseline](scale-baseline.json) and [scale MeetAI](scale-meetai.json) | Nine input variants with actual answers, citations, timings, CPU, memory, source turns and tokens |
| [topic reviews](../../../results/reference/enhancements/topic-reviews.json) and [scale reviews](../../../results/reference/enhancements/scale-reviews.json) | Digest-linked atomic facts or case outcomes |
| [fragment-profile.json](../../../results/reference/enhancements/fragment-profile.json) | Isolated old/new tokenizer performance and source preservation |
| [parser-audit.json](parser-audit.json) | Source label correction and exact comparison for each topic meeting |
| [verification.json](verification.json) | Clean-checkout tests, real-model interface and browser rendering checks |
| [topic-review.cms](topic-review.cms) | Encrypted original review material for authorized recovery |

Each topic file records its previous benchmark fingerprint and the unaffected meetings preserved after the speaker-label correction. The two affected questions were rerun under both systems on the same host. Use the committed reviewers to regenerate the scores without running inference. A changed answer digest requires a new review. [Protocol and commands](../../../DOCUMENTATION.md#reproduce-and-verify) · [Dashboard](../../../dashboard.html)
