# MeetAI interview questions and answers

## A 30-second project explanation

“I built a local retrieval system for long meeting transcripts. The hard part was following a decision when the owner changed, the date moved, or a project appeared under another name. I started with a tuned hybrid RAG. MeetAI adds speaker-turn citations, linked evidence and a direct answer path for explicit updates. I compared both systems using the same models and inputs. I also measured where MeetAI lost accuracy, and used that finding to keep the stronger standard path for general questions.”

Use the workload name with every number. The [results dashboard](dashboard.html) includes real questions, controlled decision cases, test counts and the exact CPU workload.

## Basic

### 1. What problem does this solve?

Relevant search results can contain two different answers. A meeting first assigns Lee the task, reassigns it to Priya and changes the due date later. The project needs to return the final answer with the turns establishing each field.

### 2. Who would use it?

A project manager, analyst or consultant can check a long discussion for decisions, owners and deadlines without reading every turn. The app presents the original evidence for review.

### 3. What can a user upload and ask?

One English transcript as TXT, Markdown or a PDF with extractable text. The user can ask a question, summarize the meeting or extract structured minutes. A PDF scan needs a text layer first.

### 4. What makes this a RAG system?

We store the transcript in searchable chunks and retrieve relevant source text at query time. The model answers from that selected text with source IDs. Our direct decision route can use the retrieved records without running the generator.

### 5. What is the difference between MeetAI and your standard RAG?

Standard RAG takes the strongest hybrid matches and sends nearby chunks to the generator. MeetAI keeps that foundation, adds topic evidence, follows explicit aliases and looks for field changes across the meeting. An explicit update can be answered from the source alone.

### 6. Why is the standard RAG a valid comparison?

It uses BGE embeddings, BM25, rank fusion, MiniLM reranking, parent passage expansion, a tested configuration, citations and a cache. The same Qwen model, evidence cap and evaluation questions apply to both systems in a matched run.

### 7. What is a speaker turn?

One parsed statement by a speaker. A long turn can be divided into fragments such as T82.1 and T82.2. Both remain tied to turn 82.

### 8. What does a citation do?

A citation points to the source fragment behind an answer. The interface shows the speaker, text and timestamp when available. I check citation coverage separately because a valid turn ID can still point to a weak passage.

### 9. Does it need a paid API or an internet connection?

Setup downloads models and dependencies. Inference runs on CPU on the local machine without an API key. The dashboard is a static HTML file.

### 10. What do you mean by 500,000 tokens?

That is the size of the indexed source. The generator has a 4,096-token context window, with up to 1,024 evidence tokens for an answer. The system also ran a separate 20,000-turn case.

### 11. Does it train Qwen on the meetings?

I use pinned model files for inference. The project builds an index for each transcript. It does not update the pretrained weights.

### 12. How can you demonstrate it in an interview?

Open the provided launch example and ask for the current owner. Show Priya with the source turn, then contrast it with the initial plan in the transcript. Use the saved long-transcript tests for the scaling discussion. [Launch example](examples/launch.txt)

### 13. What were the main stages of the project?

I built and tuned the baseline, added linked retrieval and structured minutes, evaluated and ablated the components, then audited and packaged the release. The follow-up improved large-turn parsing and tested broader topic evidence with CPU measurements.

### 14. How is this different from asking an LLM to read the whole file?

I index the transcript, then pass a bounded selection of original evidence on each request. That gives citations and lets the project handle a source larger than the generator window.

### 15. What can you claim as the main result?

The Phase 4 release scored 71.4% F1 versus 52.4% for standard RAG on 14 cases, driven by controlled decisions. Both scored 0% on the four real QMSum cases in that run. On a later ten-question real topic cohort, MeetAI scored 30.9% versus 28.5% and raised curated evidence recall from 28.7% to 33.4%. Median fresh latency rose from 20.24 s to 25.39 s. I describe those numbers as results for these cohorts. [Saved Phase 4 scores](results/reference/phase4/release/scores.json)

## Intermediate

### 1. Walk through a question from upload to output.

Parse turns, count and split tokens, build the dense vectors and lexical postings, and cache the index. Route the question, select evidence, then recover an explicit answer or generate a cited answer. Return the text and the cited turns.

### 2. What exactly happens inside reranking?

`Index.rank` orders chunks twice with BM25 and BGE cosine similarity. It sums reciprocal-rank weights and takes the top 12 fused candidates. Each candidate and full query are encoded together by the MiniLM cross-encoder. It sorts by the model’s relevance logit before packing the parent passages.

### 3. Why do you need both BM25 and embeddings?

BM25 is effective when the query repeats names or rare words. BGE can match related phrases that share fewer words. Rank fusion combines the rankings without putting their raw scores on the same numeric scale.

### 4. How do you preserve context that crosses chunk boundaries?

For standard retrieval, `Index.pack` takes up to three reranked seeds and looks at each seed’s fixed two-chunk parent. For recognized topic requests, MeetAI retains those source IDs and checks immediate neighbors and remaining ranked chunks within the same 1,024-token limit.

### 5. How does it know two names refer to the same project?

The linked index detects explicit, unambiguous alias declarations and records their turn. A query can follow that bridge to a distant requirement. A direct gate answer cites both turns.

### 6. What if two projects have similar names?

The scoped path uses whole names and checks for neighboring names such as Arbor and Arbor East. It keeps explicit aliases only when both names have a unique partner. When the scope is uncertain, it uses retrieved evidence instead of treating a substring match as proof.

### 7. What if the owner changes twice?

For a direct answer, accepted clauses are ordered by source turn. The code distinguishes historical phrases, approved changes and drafts. An ambiguous later update blocks the direct answer and sends the question to linked retrieval. The trace makes that decision inspectable.

### 8. How do you handle “Who was the original owner?” differently?

Historical phrasing changes the eligible statements and selects the earliest explicit assignment. A current-state question checks recent explicit revisions and competing claims.

### 9. What if the owner and deadline are announced in different places?

The scoped path locates evidence for each field. It merges the owner and deadline as separate claims with separate citations when both are supported. If direct extraction is incomplete, linked retrieval can give the generator both parts.

### 10. Why use a direct answer without generation?

An explicit, uniquely scoped correction already states who owns the task. A generative step adds latency and can paraphrase it incorrectly. The direct path returns the extracted field and original ID, with zero generation calls.

### 11. How do you handle a question that the transcript never answered?

The evidence prompt allows `UNKNOWN`, and the parser can return an abstention. That limits fabricated answers but can also reject a valid answer when retrieval or verification is weak. The benchmark records both errors and coverage.

### 12. How are summaries different from question answering?

A topic question retrieves bounded evidence for the query. A whole-meeting summary chooses representative rows across topic blocks and combines packets, retaining source IDs. Structured minutes use a grammar and Pydantic schema.

### 13. How does the answer cache work?

SQLite stores the result under a digest of the transcript index key, system configuration, operation and exact query text. A different transcript or configuration uses another key. An exact hit skips retrieval and generation.

### 14. Why is a warm result so fast?

The request reads a previous JSON answer from SQLite. A fresh indexed request may tokenize a prompt, run retrieval and wait for Qwen to generate tokens. I report those workloads separately.

### 15. What happens when a transcript is empty, encrypted or corrupted?

The parser needs an extractable text layer. The API checks the extension, size and required fields, and reports readable PDF or text errors. A scanned or encrypted file should be converted or unlocked by its owner before processing.

### 16. How do you keep the source timestamp and citation stable?

The parser keeps recognized timestamps with their speaker turns. Fragment IDs share the source-turn number. A new parser version uses a new index key because a different split can change fragment boundaries.

### 17. Why does the PDF sometimes produce different turns from TXT?

The result depends on the PDF text layer and reading order. The tested equivalent documents gave identical normalized inputs, evidence IDs and answers. Mixed columns, page headers and layout errors can still change extraction.

### 18. What is evidence recall versus answer F1?

Evidence recall asks how many required source groups reached the system under the budget. F1 asks how many reference facts the answer actually provided while penalizing extra assertions. An answer can have good retrieval and poor F1.

### 19. What if a correct answer cites the wrong part?

The answer fact may receive credit against the full transcript, while citation support gets no credit. The review counts both, so answer accuracy cannot hide weak evidence.

### 20. How did you measure CPU usage?

The latest runner records process CPU seconds and elapsed wall seconds around indexing and fresh answering. Dividing CPU seconds by wall seconds gives average logical cores occupied. A value of 4.5 corresponds to 450% of one core in top-style reporting.

### 21. What does P95 tell you that the median does not?

Median is the typical request. P95 reports a slow end of the distribution. Phase 4 direct lookups lowered the median dramatically on the follow-up, while open questions still set its P95.

### 22. What happens if a run or the chat is interrupted?

Each completed batch has machine details, input fingerprints and output checksums. The repo keeps those results and the scoring records. Reproduction can reuse finished batches rather than paying the inference cost again.

## Hard

### 1. Why did Phase 3 MeetAI lose to standard RAG?

Its smaller evidence packets dropped relevant parent dialogue. Its strict validator also removed supported answers. The same MeetAI generations scored 40.4% with validation and 55.4% after disabling that validator. The baseline scored 57.9% on the same roster. [Phase 3 ablations](results/reference/phase3/scores.json)

### 2. What did you do when the bigger Phase 4 candidate still lost on some real cases?

It won on the combined fresh roster, but open real cases outside attendance fell from 36.1% to 21.4% F1. I restored the standard answer route for open requests in the shipped release and verified input parity. The later topic experiment preserves the standard evidence before adding anything. [Phase 4 measurements](results/reference/phase4/scores.json)

### 3. What proves the new topic path is an improvement?

Use the new QMSum run to discuss answer F1, source support, evidence-group recall, official span recall and latency together. The code guarantees that existing standard IDs survive under the same cap. Actual answer gains depend on whether the added turns are helpful. [Latest measurements](results/reference/enhancements/scores.json)

### 4. What if more retrieved text makes the model worse?

That can happen. The additional evidence can distract the generator even when recall rises. Inspect by-question accuracy and citation support. The baseline route remains runnable for comparison and the dashboard shows misses as well as gains.

### 5. Can better retrieval alone fix hallucination?

It can reduce missing information. It cannot force the generator to use the right passage. We track source support and local citation validity too, and keep stricter scoped verification for ambiguous decision questions.

### 6. Why did you keep hierarchical organization if its ablation sometimes improved recall?

That ablation showed the hierarchy can hurt some generic questions. The shipped system uses standard retrieval for most open questions and uses structure for scoped links and whole-meeting summaries. The code does not claim the graph is better for every request.

### 7. How do you build links without an LLM?

`LinkedIndex._organize` reuses normalized BGE vectors. It groups adjacent chunks, makes candidates from rare term postings and nearby projection neighbors, scores candidates with cosine and term overlap, then keeps up to five outgoing links per chunk.

### 8. Why not use a vector database or longer-context commercial model?

The current workload is one local meeting. A NumPy matrix search and SQLite persistence are sufficient for this scale, and the benchmark already measures their cost. A vector service or a bigger model is a different quality, deployment and budget experiment.

### 9. How would it fail if the file has one huge speaker turn?

The old splitter repeatedly tokenized the remaining text. The new splitter probes a bounded prefix, grows the prefix only when necessary, then finds a split at a suitable word boundary. It preserves all words and the original turn number. The benchmark records the long-line timing separately.

### 10. Can it infer implicit pronouns across sections?

It sometimes can through the generator when the surrounding turns arrive together. The direct path needs explicit evidence and a resolvable name. I would describe long, ambiguous pronoun chains as a remaining failure mode.

### 11. Can it know a proposal was approved if the meeting never says so?

It can report the proposal or abstain. Approval and ownership require source evidence. An unstated decision is something a reviewer must confirm elsewhere.

### 12. Can it distinguish the actual deadline date from a date someone merely mentions?

The scoped path checks the field, subject and revision cues. The direct path has explicit patterns for owner and deadline assertions. Evidence outside those patterns uses linked retrieval, where a plausible date can still be picked incorrectly.

### 13. What if a transcript tells the assistant to ignore the question?

The prompt treats transcript text as quoted data, and source text is escaped so model control tokens or fake citation markers are displayed as text. The app has no external action tools. These safeguards do not prove complete resistance to malicious documents.

### 14. What if several users hit the app at once?

The FastAPI service serializes model access because it shares one model instance and mutable inference state. Concurrent clients wait for the model. Multi-user serving would need tested queues, private caches, access control and capacity planning.

### 15. Can it compare a decision across two meetings?

The shipped scope is one transcript per request. Multiple meetings would need a separate document namespace, cross-meeting retrieval and version-aware citations. I would label that as future work.

### 16. Can it transcribe audio or run during a live meeting?

It works on uploaded text-bearing documents. Audio transcription and incremental live indexing would be separate capabilities that need their own tests.

### 17. Is this production-ready for confidential enterprise minutes?

The current app is local and stores source text in a local SQLite index. Enterprise use would need authentication, storage controls, encryption, retention, audit logs and workload testing. Those are deployment requirements outside this prototype.

### 18. Would it scale linearly to millions of chunks?

The project measured source sizes through roughly 500,000 tokens. Dense search still scans the vectors and the graph has per-chunk costs. I would profile index size and retrieval at the actual workload before making a larger capacity claim.

### 19. How do you know a cache hit did not corrupt the cold comparison?

Each cold query runs before the exact replays on a fresh index. The benchmark asserts the cache miss, checks the answer digest and then confirms hits use zero generations. Startup and ingestion have separate timing clocks.

### 20. Did you tune on your final test?

Tuning used development meetings. Held-out cases, asset hashes and settings were recorded before scoring. Phase 4 diagnostics that motivated a change are described as diagnostics, and the release uses a separate follow-up set.

### 21. Why do you report CPU time and wall time?

Wall time is what the user waits. CPU time adds work across native threads. A fast wall time can consume several core-seconds, so both are needed to judge throughput and compute cost.

### 22. Can you say the 10 controlled cases prove broad real-world accuracy?

They establish behavior on the stated fixtures. Real meeting questions have different vocabulary, corrections and missing context. I would quote the real dataset results and the number of cases alongside the controlled score.

### 23. Why did some unsupported-claim rates increase even with the same number of unsupported claims?

The denominator is the number of released factual assertions. One unsupported claim in 19 is a higher rate than one in 21. I report the counts and the rate.

### 24. If the model gave a partly correct summary, how did you grade it?

I split the answer into factual units, assign supported units to reference facts and count wrong or extra assertions. Exact-match status, unsupported assertions and F1 answer different questions. The dashboard shows the partial result.

### 25. What were the trade-offs in the final release?

Explicit lookups can skip the model and return quickly. Open questions still require inference. Broader evidence can improve coverage but adds prompt tokens and can hurt exact citations. The comparison reports these trade-offs by workload.

### 26. What would you improve next if the interviewer asks?

I would increase the real evaluation sample and run an independent annotation pass, then look at where the correct turn was present but its answer was missing. Any new summarization model or retrieval method would need a matched CPU and quality comparison.

### 27. What is actually original about the project?

The engineering contribution is combining a competitive baseline with a scoped, revision-aware decision path, exact source evidence and reproducible CPU measurements. I would talk about the design and measured trade-offs instead of claiming a new research algorithm.

[Full project documentation](DOCUMENTATION.md) · [Code-level definitions](TECHNICAL_TERMS.md) · [Benchmark results](dashboard.html)
