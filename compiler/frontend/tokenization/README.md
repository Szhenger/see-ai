# frontend/tokenization — the training-data ingress

The frontend's second input path: the model goes `ingressor → accountant →
topology → computation`, the data comes through here, and the two meet at
the accountant
([compiler.md](../../../docs/compiler.md#the-data-path-the-corpus-is-an-input-too)).
`corpus_ingress.{h,cc}` is only the compile-time driver. The stages
themselves live in `source/tokenizer/` (`text_ingest` over
`byte_level_bpe`), the tree the package vendors, so the device re-runs them
on its own data; code placed here alone would never reach it.

1. **documents** — a `.txt` is one; a `.jsonl` has one `{"text"}` or
   `{"prompt", "response"}` per line.
2. **sanitize** — removes invalid UTF-8 bytes, control characters other than
   tab, newline and carriage return, and the bidirectional override and
   isolate characters; a document left empty is dropped. Nothing is
   normalized: the core refuses a tokenizer that needs a normalizer.
3. **deduplicate** — exact, by the sanitized bytes' hash; later twins
   dropped.
4. **encode** — byte-level BPE from the SMF tokenizer section only (no
   `--tokenizer` flag exists); a document with no ids, or a chat pair with
   no response ids, is dropped as degenerate.
5. **pack** — documents joined by the document separator (the EOS, or
   `<|endoftext|>` when the EOS is the ChatML turn end `<|im_end|>`), cut
   into `S + 1`-id windows, never padded (every position is a loss target);
   a window equal to an earlier one (ids and mask) is dropped before any
   split.

Every dropped document is recorded by index and reason in the **manifest**,
every dropped window counted. `seeml-update-compile --data` holds the corpus
to the model (tokenizer identity, geometry, every id below the narrowest
embedding table), writes raw text's `<out>/corpus.sds` and
`<out>/corpus_manifest.json`, and pins the plan to the corpus by hash (v22
`corpus_hash`, `kDataFlagCorpusPinned`): the device refuses any other.

Not defended here: well-formed poisoned data. The gate and a held-out set
the training source cannot influence are that defense.
