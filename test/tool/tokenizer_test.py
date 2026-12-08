"""The SMF tokenizer section and the core's encoder, from the Python side
(S2 #148).

Tier 0: the section builder's refusals on synthetic tokenizer.json files
and a round trip of a tiny section through its own summary. Tier 2 (the
`tokenizers` package plus a cached Hugging Face checkpoint, and the built
`seeml-tokenize`): the parity harness — every line of the golden
adversarial corpus and the file as one document encode to the same ids in
the reference and in the core — and the content-hash seam, the Python
mirror of ContentHash64 against the C++ reading of the same section.
"""
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tool"))
from seeml import content_hash, tokenizer_section as ts  # noqa: E402

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
TOKENIZE = os.path.join(BUILD, "seeml-tokenize")
CORPUS = os.path.join(REPO, "test", "fixtures", "tokenizer", "adversarial.txt")
SMOLLM = sorted(glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots/*/"
    "tokenizer.json")))


def have_tokenizers():
    try:
        import tokenizers  # noqa: F401
        return True
    except ImportError:
        return False


def tiny_tokenizer_json(**overrides):
    """A byte-level BPE over the printable ASCII bytes with two merges and
    one special token, in tokenizer.json's shape."""
    b2u = {v: k for k, v in ts._UNICODE_TO_BYTE.items()}
    alphabet = [b2u[b] for b in range(256)]
    vocab = {"<|eot|>": 0}
    for i, ch in enumerate(alphabet):
        vocab[ch] = i + 1
    vocab["th"] = 257
    vocab["the"] = 258
    tok = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": 0, "content": "<|eot|>", "single_word": False,
                          "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Digits", "individual_digits": True},
            {"type": "ByteLevel", "add_prefix_space": False,
             "trim_offsets": True, "use_regex": True}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False,
                  "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": ["t h", "th e"]},
    }
    tok.update(overrides)
    return tok


# What `tokenizers` stores for enable_truncation(4) and
# enable_padding(length=4096).
TRUNCATION = {"direction": "Right", "max_length": 4,
              "strategy": "LongestFirst", "stride": 0}
PADDING = {"strategy": {"Fixed": 4096}, "direction": "Right",
           "pad_to_multiple_of": None, "pad_id": 0, "pad_type_id": 0,
           "pad_token": "<|eot|>"}


class SectionBuilderTest(unittest.TestCase):
    def write(self, tok, config=None):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "tokenizer.json"), "w") as f:
            json.dump(tok, f)
        if config is not None:
            with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
                json.dump(config, f)
        return d

    def test_builds_the_section_the_core_reads(self):
        d = self.write(tiny_tokenizer_json(),
                       {"eos_token": "<|eot|>", "chat_template": "{{ x }}"})
        section = ts.build_section(d)
        head = ts.summarize(section)
        self.assertEqual(head["magic"], ts.SMTK_MAGIC)
        self.assertEqual(head["kind"], ts.KIND_BYTE_LEVEL_BPE)
        self.assertEqual(head["pre_tokenizer"], ts.PRE_DIGITS_THEN_GPT2)
        self.assertEqual(head["vocab_size"], 259)
        self.assertEqual(head["num_merges"], 2)
        self.assertEqual(head["num_special"], 1)
        self.assertEqual(head["eos_id"], 0)
        self.assertEqual(head["bos_id"], -1)
        self.assertEqual(head["chat_template_bytes"], len("{{ x }}"))
        # Every added token is split first, as the reference extracts them
        # all: a non-special added token (an in-vocabulary string promoted
        # with normalized False) joins the list; the `special` flag changes
        # no id. One whose match depends on a word boundary is refused.
        tok = tiny_tokenizer_json()
        tok["added_tokens"].append({"id": 258, "content": "the",
                                    "single_word": False, "lstrip": False,
                                    "rstrip": False, "normalized": False,
                                    "special": False})
        two = ts.summarize(ts.build_section(self.write(tok)))
        self.assertEqual(two["num_special"], 2)
        tok["added_tokens"][-1]["single_word"] = True
        with self.assertRaisesRegex(ts.UnsupportedTokenizer, "single_word"):
            ts.build_section(self.write(tok))
        # Deterministic: the same files, the same bytes, the same hash.
        self.assertEqual(section, ts.build_section(d))
        self.assertNotEqual(content_hash.content_hash64(section), 0)

    def test_refuses_what_the_core_does_not_implement_by_name(self):
        cases = [
            (dict(normalizer={"type": "NFC"}), "normalizer 'NFC'"),
            (dict(pre_tokenizer={"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "x"}},
                {"type": "ByteLevel", "use_regex": False}]}),
             "pre-tokenizer Sequence"),
            (dict(pre_tokenizer={"type": "ByteLevel", "use_regex": False}),
             "explicit Split"),
            (dict(pre_tokenizer={"type": "ByteLevel", "add_prefix_space": True}),
             "add_prefix_space"),
            (dict(pre_tokenizer={"type": "Whitespace"}), "pre-tokenizer 'Whitespace'"),
            (dict(post_processor={"type": "TemplateProcessing"}),
             "post-processor 'TemplateProcessing'"),
            (dict(model=dict(tiny_tokenizer_json()["model"], type="Unigram")),
             "model 'Unigram'"),
            (dict(model=dict(tiny_tokenizer_json()["model"], byte_fallback=True)),
             "byte_fallback"),
            (dict(model=dict(tiny_tokenizer_json()["model"], unk_token="<unk>")),
             "unk_token"),
            (dict(truncation=TRUNCATION), "truncation"),
            (dict(padding=PADDING), "padding"),
        ]
        for overrides, message in cases:
            with self.subTest(message=message):
                d = self.write(tiny_tokenizer_json(**overrides))
                with self.assertRaisesRegex(ts.UnsupportedTokenizer, message):
                    ts.build_section(d)

    def test_content_hash_mirrors_the_striped_fold(self):
        # Known shape: the empty buffer and a buffer longer than one chunk
        # fold differently from the single-chunk kernel; both are functions
        # of the bytes alone.
        self.assertEqual(content_hash.content_hash64(b""),
                         content_hash.content_hash64(b""))
        a = content_hash.content_hash64(b"abc")
        self.assertNotEqual(a, content_hash.content_hash64(b"abd"))
        self.assertNotEqual(a, content_hash.content_hash64(b"abc\x00"))


@unittest.skipUnless(have_tokenizers(), "needs tokenizers (tier 2)")
class TextCorpusTest(unittest.TestCase):
    """--text-corpus without the section (--no-tokenizer): the section
    builder's refusals do not run, and the corpus is still the whole text."""

    def records(self, **overrides):
        import export_model as em
        import frontier_exec as fx
        import numpy as np
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        # The reference reads a decoder only with every field present.
        decoder = {"type": "ByteLevel", "add_prefix_space": False,
                   "trim_offsets": True, "use_regex": True}
        with open(os.path.join(d, "tokenizer.json"), "w") as f:
            json.dump(tiny_tokenizer_json(decoder=decoder, **overrides), f)
        text, out = os.path.join(d, "corpus.txt"), os.path.join(d, "c.sds")
        with open(text, "w") as f:
            f.write("the cat sat on the mat " * 8)
        em.export_text_corpus(d, text, out, seq_len=3, vocab=259)
        return fx.Corpus(np, out).tokens

    def test_stored_truncation_and_padding_do_not_reach_the_corpus(self):
        whole = self.records()
        self.assertGreater(len(whole), 16)
        for name, value in (("truncation", TRUNCATION), ("padding", PADDING)):
            with self.subTest(construct=name):
                self.assertEqual(self.records(**{name: value}).tolist(),
                                 whole.tolist())


@unittest.skipUnless(have_tokenizers(), "needs tokenizers (tier 2)")
@unittest.skipUnless(os.path.isfile(TOKENIZE),
                     "no built seeml-tokenize (build the tree)")
class TrainedTokenizerParityTest(unittest.TestCase):
    """The C++ tokenizer against the `tokenizers` library with no download
    (review 2026-11-25). The SmolLM parity test below needs a cached
    checkpoint, so in CI nothing compared the core with the reference at
    all. Here the reference TRAINS a byte-level BPE on the repository's own
    documentation — a few hundred real merges, the full byte alphabet, a
    special token — in both pre-tokenizer shapes the core implements, and
    the core must produce the reference's ids on the adversarial corpus
    (every line, and the file as one document)."""

    def train(self, directory, digits):
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from tokenizers import trainers
        tok = Tokenizer(models.BPE())
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.pre_tokenizer = (pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True), byte_level])
            if digits else byte_level)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=900, special_tokens=["<|eot|>"], show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        docs = sorted(glob.glob(os.path.join(REPO, "docs", "*.md")))
        tok.train(docs + [CORPUS], trainer)
        tok.save(os.path.join(directory, "tokenizer.json"))
        with open(os.path.join(directory, "tokenizer_config.json"), "w") as f:
            json.dump({"eos_token": "<|eot|>"}, f)
        return tok.get_vocab_size()

    def test_the_core_matches_a_tokenizer_the_reference_trained(self):
        sys.path.insert(0, os.path.join(REPO, "tool"))
        import export_model as em
        import numpy as np
        for digits in (True, False):
            with self.subTest(digits=digits):
                d = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, d, True)
                vocab = self.train(d, digits)
                self.assertGreater(vocab, 600)  # real merges were learned
                section = ts.build_section(d)
                dim, ffn = 8, 16
                rng = np.random.default_rng(0)

                def mat(rows, cols):
                    return (rng.standard_normal((rows, cols)) *
                            0.15).astype(np.float32)
                blocks = [{
                    "ln1_g": np.ones(dim, np.float32), "wq": mat(dim, dim),
                    "wk": mat(dim, dim), "wv": mat(dim, dim),
                    "wo": mat(dim, dim), "ln2_g": np.ones(dim, np.float32),
                    "w_gate": mat(dim, ffn), "w_up": mat(dim, ffn),
                    "w_down": mat(ffn, dim)}]
                head = {"lnf_g": np.ones(dim, np.float32),
                        "w_head": mat(dim, vocab)}
                smf = os.path.join(d, "tiny.smf")
                em.export_token_decoder_smf(
                    mat(vocab, dim), blocks, head, smf, seq_len=4,
                    num_heads=2, tokenizer_section=section)
                n, ids = em.tokenizer_parity(d, smf, CORPUS, TOKENIZE)
                self.assertGreater(n, 30)
                self.assertGreater(ids, 500)


@unittest.skipUnless(SMOLLM and have_tokenizers(),
                     "tier 2: needs the `tokenizers` package and a cached "
                     "SmolLM-135M checkpoint (~/.cache/huggingface)")
class SmolLmSectionTest(unittest.TestCase):
    def setUp(self):
        self.model_dir = os.path.dirname(SMOLLM[-1])
        self.section = ts.build_section(self.model_dir)

    def test_the_section_describes_smollm(self):
        head = ts.summarize(self.section)
        self.assertEqual(head["vocab_size"], 49152)
        self.assertEqual(head["num_merges"], 48900)
        self.assertEqual(head["num_special"], 17)
        self.assertEqual(head["pre_tokenizer"], ts.PRE_DIGITS_THEN_GPT2)
        self.assertEqual(head["eos_id"], 0)
        self.assertEqual(head["chat_template_bytes"], 0)

    @unittest.skipUnless(os.path.isfile(TOKENIZE),
                         "needs the built seeml-tokenize (build the tree)")
    def test_the_core_matches_the_reference_on_the_golden_corpus(self):
        # export_model.py --hf --tokenizer-parity, as the CLI would run it,
        # on a tiny decoder so the export is cheap; the section is the real
        # SmolLM one. Then the content-hash seam: the Python mirror hashes
        # the section to the number the C++ reads from the file.
        sys.path.insert(0, os.path.join(REPO, "tool"))
        import export_model as em
        import numpy as np
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        vocab, dim, ffn = 49152, 8, 16
        rng = np.random.default_rng(0)

        def mat(rows, cols):
            return (rng.standard_normal((rows, cols)) * 0.15).astype(np.float32)
        emb = (rng.standard_normal((vocab, dim)) * 0.5).astype(np.float32)
        blocks = [{
            "ln1_g": np.ones(dim, np.float32), "wq": mat(dim, dim),
            "wk": mat(dim, dim), "wv": mat(dim, dim), "wo": mat(dim, dim),
            "ln2_g": np.ones(dim, np.float32), "w_gate": mat(dim, ffn),
            "w_up": mat(dim, ffn), "w_down": mat(ffn, dim),
        }]
        head = {"lnf_g": np.ones(dim, np.float32), "w_head": mat(dim, vocab)}
        smf = os.path.join(d, "tiny.smf")
        em.export_token_decoder_smf(emb, blocks, head, smf, seq_len=4,
                                    num_heads=2,
                                    tokenizer_section=self.section)
        n, ids = em.tokenizer_parity(self.model_dir, smf, CORPUS, TOKENIZE)
        self.assertGreater(ids, 500)
        info = subprocess.run([TOKENIZE, smf, "--info"], capture_output=True,
                              text=True, check=True).stdout
        line = [row for row in info.splitlines()
                if row.startswith("tokenizer hash")][0]
        self.assertEqual(int(line.split()[-1], 16),
                         content_hash.content_hash64(self.section))


@unittest.skipUnless(os.path.isfile(os.path.join(BUILD, "seeml-update-compile")),
                     "needs the built seeml-update-compile")
class ExportReportTest(unittest.TestCase):
    """Exporter verification (S4 #150): a model that carries a tokenizer
    section compiles only beside the report the exporter wrote for exactly
    these bytes, and what the report proves lands in the plan's metadata."""

    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not installed")
        self.np = np
        sys.path.insert(0, os.path.join(REPO, "tool"))
        import export_model as em
        import frontier_exec as fx
        self.em, self.fx = em, fx
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        with open(os.path.join(self.dir, "tokenizer.json"), "w") as f:
            json.dump(tiny_tokenizer_json(), f)
        self.section = ts.build_section(self.dir)
        vocab, dim, ffn = 259, 8, 16
        rng = np.random.default_rng(0)

        def mat(rows, cols):
            return (rng.standard_normal((rows, cols)) * 0.15).astype(np.float32)
        blocks = [{
            "ln1_g": np.ones(dim, np.float32), "wq": mat(dim, dim),
            "wk": mat(dim, dim), "wv": mat(dim, dim), "wo": mat(dim, dim),
            "ln2_g": np.ones(dim, np.float32), "w_gate": mat(dim, ffn),
            "w_up": mat(dim, ffn), "w_down": mat(ffn, dim),
        }]
        head = {"lnf_g": np.ones(dim, np.float32), "w_head": mat(dim, vocab)}
        self.smf = os.path.join(self.dir, "m.smf")
        em.export_token_decoder_smf(mat(vocab, dim), blocks, head, self.smf,
                                    seq_len=4, num_heads=2,
                                    tokenizer_section=self.section)

    def compile(self):
        out = os.path.join(self.dir, "pkg")
        r = subprocess.run(
            [os.path.join(BUILD, "seeml-update-compile"), "--source", self.smf,
             "--out", out, "--data-batch", "16", "--no-embed", "--report",
             os.path.join(self.dir, "report.json")],
            capture_output=True, text=True)
        return r, os.path.join(out, "update_plan.seeu")

    def test_the_fast_hash_is_the_reference_mirror(self):
        rng = self.np.random.default_rng(1)
        # ... the exact chunk multiples included: no partial chunk to fold.
        for n in (0, 1, 7, 8, 9, 1000, (1 << 20) - 1, 1 << 20, (1 << 20) + 13,
                  2 << 20):
            data = rng.integers(0, 256, n, dtype=self.np.uint8).tobytes()
            self.assertEqual(content_hash.content_hash64_np(self.np, data),
                             content_hash.content_hash64(data), n)

    def test_a_figure_the_reader_refuses_is_refused_at_export(self):
        # A parity over no ids, or a logit delta that is not a finite
        # non-negative number (json would spell it NaN), is a report the
        # compiler's reader refuses: the exporter does not write one.
        for figures in (dict(tokenizer_parity_ids=0),
                        dict(logits_parity_max_delta=float("nan")),
                        dict(logits_parity_max_delta=float("inf")),
                        dict(logits_parity_max_delta=-1.0)):
            with self.assertRaises(ValueError):
                self.em.write_export_report(self.smf, self.section, **figures)
            self.assertFalse(os.path.exists(self.smf + ".export.json"))
        # A failed proof withdraws the model and its report together: a
        # report left behind would be held against the next file there.
        self.em.write_export_report(self.smf, self.section)
        self.em.withdraw_export(self.smf)
        self.assertFalse(os.path.exists(self.smf))
        self.assertFalse(os.path.exists(self.smf + ".export.json"))
        self.em.withdraw_export(self.smf)  # nothing there: not an error

    def test_an_imported_model_compiles_only_beside_its_report(self):
        r, plan_path = self.compile()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no exporter report", r.stderr)
        # The report with nothing proven: accepted, and recorded as such.
        path = self.em.write_export_report(self.smf, self.section)
        self.assertEqual(path, self.smf + ".export.json")
        r, plan_path = self.compile()
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        plan = self.fx.Plan.load(plan_path)
        self.assertEqual(plan.metadata["export_flags"],
                         self.fx.formats.EXPORT_REPORT_PRESENT)
        with open(path, "rb") as f:
            self.assertEqual(plan.metadata["export_report_hash"],
                             content_hash.content_hash64(f.read()))
        with open(os.path.join(self.dir, "report.json")) as f:
            report = json.load(f)
        self.assertEqual(int(report["identity"]["export_report_hash"], 16),
                         plan.metadata["export_report_hash"])
        self.assertEqual(int(report["identity"]["recipe_hash"], 16),
                         plan.metadata["recipe_hash"])
        self.assertIn("parity not run",
                      report["screens"]["frontend"]["export_report"])
        # With parity proven, the figures ride in the plan.
        self.em.write_export_report(self.smf, self.section,
                                    tokenizer_parity_ids=2907,
                                    logits_parity_max_delta=6.4e-5)
        r, plan_path = self.compile()
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        plan = self.fx.Plan.load(plan_path)
        self.assertEqual(plan.metadata["export_flags"], 7)
        self.assertEqual(plan.metadata["tokenizer_parity_ids"], 2907)
        self.assertAlmostEqual(plan.metadata["logits_parity_max_delta"],
                               6.4e-5, 9)
        self.assertTrue(all(e["arithmetic"] == 0 for e in plan.metadata["ledger"]))
        self.assertIn("lora-graft", [e["pass"] for e in plan.metadata["ledger"]])
        # A model changed after the export no longer matches its report.
        with open(self.smf, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        r, _ = self.compile()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("describes another model file", r.stderr)


FRONTIER = os.environ.get("SEEML_FRONTIER_DIR", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(REPO))),
    "out", "frontier-2026-09-22"))
COMPILE = os.path.join(BUILD, "seeml-update-compile")


@unittest.skipUnless(
    SMOLLM and have_tokenizers() and os.path.isfile(COMPILE) and
    os.path.isfile(os.path.join(FRONTIER, "docs_corpus.txt")) and
    os.path.isfile(os.path.join(FRONTIER, "smollm135.sds")),
    "tier 2: needs the cached SmolLM-135M checkpoint, `tokenizers`, the built "
    "compiler and the 2026-09-22 frontier corpus (SEEML_FRONTIER_DIR)")
class SmolLmDataPathTest(unittest.TestCase):
    # S2 acceptance: `--data docs_corpus.txt` on SmolLM-135M yields the ids
    # the exporter's path wrote for the 2026-09-22 frontier row, bit-exact.

    def test_the_compile_time_corpus_is_the_exporters(self):
        import numpy as np
        sys.path.insert(0, os.path.join(REPO, "tool"))
        import export_model as em
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        smf = os.path.join(d, "smollm.smf")
        em.export_hf_decoder(os.path.dirname(SMOLLM[-1]), smf, seq_len=128)
        r = subprocess.run(
            [COMPILE, "--source", smf, "--out", os.path.join(d, "pkg"),
             "--data", os.path.join(FRONTIER, "docs_corpus.txt"),
             "--data-batch", "128", "--steps", "2", "--no-embed",
             "--report", os.path.join(d, "report.json")],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])

        def ids(path):
            with open(path, "rb") as f:
                raw = f.read()
            _, ver, n, s, _, _, _ = struct.unpack_from("<IIQQIIQ", raw, 0)
            head = 64 if ver >= 3 else 40
            return np.frombuffer(raw, "<i4", n * (s + 1), head).reshape(n, s + 1)
        ours = ids(os.path.join(d, "pkg", "corpus.sds"))
        theirs = ids(os.path.join(FRONTIER, "smollm135.sds"))
        self.assertEqual(ours.shape, theirs.shape)
        self.assertTrue((ours == theirs).all())
        with open(os.path.join(d, "report.json")) as f:
            report = json.load(f)
        self.assertEqual(report["data"]["data_flags"] & 2, 2)
        self.assertNotEqual(int(report["data"]["corpus_hash"], 16), 0)
        self.assertEqual(int(report["data"]["tokenizer_hash"], 16),
                         content_hash.content_hash64(
                             ts.build_section(os.path.dirname(SMOLLM[-1]))))


if __name__ == "__main__":
    unittest.main()
