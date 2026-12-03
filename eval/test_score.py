"""Tests for eval/score.py. The items here are format examples written for
the tests, not part of the seed set.

    python3 -m unittest discover -s eval -p 'test_*.py'
"""

import io
import json
import stat
import sys
import tempfile
import unicodedata
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

ITEMS = [
    {"id": "t-01", "category": "kiến thức", "prompt": "Thủ đô của Việt Nam là thành phố nào?", "scoring": "contains", "answers": ["Hà Nội"]},
    {"id": "t-02", "category": "chính tả", "prompt": "Thêm dấu cho câu sau: toi di hoc", "scoring": "exact", "answers": ["Tôi đi học."]},
    {"id": "t-03", "category": "phân loại", "prompt": "Câu sau tích cực hay tiêu cực: \"Chờ cả tiếng chưa có món.\"", "scoring": "choice", "choices": ["tích cực", "tiêu cực", "trung tính"], "answers": ["tiêu cực"]},
    {"id": "t-04", "category": "đời sống", "prompt": "Viết tin nhắn xin nghỉ chiều nay.", "scoring": "manual", "answers": []},
    {"id": "t-05", "category": "", "prompt": "", "scoring": "", "answers": [], "choices": []},
    {"id": "t-06", "category": "kiến thức", "prompt": "Tỉnh nào có tên gọi nghĩa là 'hoà bình'?", "scoring": "contains", "answers": ["Hoà Bình"], "system": "Trả lời ngắn."},
    {"id": "t-07", "category": "kiến thức", "prompt": "lỗi", "scoring": "contains", "answers": ["x"]},
]
# What the fake model answers, by prompt.
ANSWERS = {
    "Thủ đô của Việt Nam là thành phố nào?": "Thủ đô của Việt Nam là Hà Nội.",
    "Thêm dấu cho câu sau: toi di hoc": "toi di hoc",
    "Câu sau tích cực hay tiêu cực: \"Chờ cả tiếng chưa có món.\"": "tiêu cực",
    "Viết tin nhắn xin nghỉ chiều nay.": "Chào anh, em xin phép nghỉ chiều nay ạ.",
    "Tỉnh nào có tên gọi nghĩa là 'hoà bình'?": "Đó là tỉnh HÒA BÌNH.",
}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = score.main(argv)
    return code, out.getvalue(), err.getvalue()


class NormalizeTest(unittest.TestCase):
    def test_unicode_forms_and_case(self):
        nfd = unicodedata.normalize("NFD", "Việt Nam")
        self.assertNotEqual(nfd, "Việt Nam")
        self.assertEqual(score.norm(nfd), "việt nam")
        self.assertEqual(score.norm("  ĐÀ   NẴNG!! "), "đà nẵng")
        self.assertEqual(score.norm("«Huế»."), "huế")

    def test_tone_placement_variants(self):
        for old, new in [("Hòa Bình", "hoà bình"), ("thủy điện", "thuỷ điện"), ("khỏe", "khoẻ"), ("qúy", "quý"), ("ủy ban", "uỷ ban")]:
            self.assertEqual(score.norm(old), score.norm(new), old)
        # Closed syllables and other vowel pairs have one placement only.
        self.assertEqual(score.norm("Hoàng"), "hoàng")
        self.assertEqual(score.norm("múa"), "múa")
        self.assertEqual(score.norm("hoạch"), "hoạch")

    def test_plain(self):
        self.assertEqual(score.plain("Đà Nẵng"), "da nang")
        self.assertEqual(score.plain("Tôi đi học."), score.plain("toi di hoc"))

    def test_matching(self):
        self.assertTrue(score.matches("contains", "Thủ đô là Hà Nội.", ["Hà Nội"]))
        self.assertTrue(score.matches("contains", "Thủ đô là HÀ NỘI", ["hà nội"]))
        self.assertFalse(score.matches("contains", "Hà Nội", ["Nộ"]))  # whole words only
        self.assertFalse(score.matches("contains", "Thanh Hoá", ["Hoa"]))  # a tone mark is a different word
        self.assertTrue(score.matches("contains", "Thanh Hoá", ["Hoa"], score.plain))
        self.assertTrue(score.matches("exact", "Tôi đi học", ["Tôi đi học."]))
        self.assertFalse(score.matches("exact", "Tôi đi học rồi", ["Tôi đi học."]))
        self.assertTrue(score.matches("choice", "tiêu cực", ["Tiêu cực"]))


class CheckTest(unittest.TestCase):
    def errors(self, item):
        return score.check_item(item)

    def test_examples_are_valid(self):
        for item in ITEMS:
            self.assertEqual(self.errors(item), [], item["id"])

    def test_problems(self):
        base = dict(ITEMS[0])
        self.assertIn("unknown field 'answer'", self.errors({**base, "answer": "x"})[0])
        self.assertIn("NFC", self.errors({**base, "prompt": unicodedata.normalize("NFD", base["prompt"])})[0])
        self.assertIn("non-empty answer", self.errors({**base, "answers": ["  "]})[0])
        self.assertIn("scoring must be", self.errors({**base, "scoring": "fuzzy"})[0])
        self.assertIn("among the choices", self.errors({**ITEMS[2], "answers": ["vui"]})[0])
        self.assertIn("distinct", self.errors({**ITEMS[2], "choices": ["Có", "có"], "answers": ["có"]})[0])
        self.assertIn("must be a int", self.errors({**base, "max_tokens": True})[0])
        # Unknown fields are reported even on items not written yet.
        self.assertTrue(self.errors({"id": "x", "prompt": "", "answr": []}))

    def test_seed_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "seed.jsonl"
            write_jsonl(p, [ITEMS[0], ITEMS[0], {"prompt": "x"}])
            _, errors = score.load_seed(p)
            self.assertTrue(any("duplicate id" in e for e in errors))
            self.assertTrue(any("missing id" in e for e in errors))
            self.assertEqual(call(["check", str(p)])[0], 1)

    def test_shipped_seed_is_valid(self):
        items, errors = score.load_seed(score.DEFAULT_SEED)
        self.assertEqual(errors, [])
        self.assertEqual(len(items), 30)
        self.assertEqual(len({i["id"] for i in items}), 30)


class RunReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.seed = self.dir / "seed.jsonl"
        write_jsonl(self.seed, ITEMS)
        self.args_log = self.dir / "args.jsonl"
        model = self.dir / "fake_model"
        model.write_text(f"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
with open({str(self.args_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(args, ensure_ascii=False) + "\\n")
prompt = args[args.index("--prompt") + 1]
if prompt == "lỗi":
    print("error: something broke", file=sys.stderr)
    sys.exit(2)
print({ANSWERS!r}[prompt])
""", encoding="utf-8")
        model.chmod(model.stat().st_mode | stat.S_IXUSR)
        self.model = model

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_then_grade(self):
        results = self.dir / "results.jsonl"
        code, out, err = call(["run", str(self.seed), "--binary", str(self.model), "--out", str(results)])
        self.assertEqual(code, 0, err)
        # 6 written items: t-01, t-03, t-06 right; t-02 right only without diacritics; t-07 failed; t-04 manual.
        self.assertIn("items: 7 (6 written, 1 not written yet), 1 failed to run", out)
        self.assertIn("auto-scored:  3/5 (60.0%) strict; 4/5 (80.0%) ignoring diacritics", out)
        self.assertIn("manual:       0 of 1 graded", out)
        self.assertIn("(right without diacritics)", out)

        calls = [json.loads(line) for line in self.args_log.read_text(encoding="utf-8").splitlines()]
        choice = next(c for c in calls if c[c.index("--prompt") + 1].startswith("Câu sau"))
        self.assertEqual([choice[i + 1] for i, a in enumerate(choice) if a == "--choice"], ["tích cực", "tiêu cực", "trung tính"])
        self.assertTrue(all("--chat" in c and c[c.index("--temp") + 1] == "0" for c in calls))
        sys_call = next(c for c in calls if "--system" in c)
        self.assertEqual(sys_call[sys_call.index("--system") + 1], "Trả lời ngắn.")

        # A native speaker grades the manual item; the report picks it up.
        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        self.assertIn("_meta", rows[0])
        for r in rows:
            if r.get("id") == "t-04":
                self.assertIsNone(r["grade"])
                r["grade"] = 1
        write_jsonl(results, rows)
        code, out, _ = call(["report", str(self.seed), str(results), "--quiet", "--json", str(self.dir / "s.json")])
        self.assertEqual(code, 0)
        self.assertIn("manual:       1 of 1 graded, mean grade 1.00", out)
        # Without a seed argument, the seed `run` recorded in the results is used.
        code, out2, err = call(["report", str(results), "--quiet"])
        self.assertEqual((code, out2, err), (0, out, ""))
        s = json.loads((self.dir / "s.json").read_text(encoding="utf-8"))["summary"]
        self.assertEqual(s["by_category"]["kiến thức"], {"n": 3, "strict": 2.0, "ignoring_diacritics": 2.0})

        # Results may hold grades: never overwritten silently.
        code, _, err = call(["run", str(self.seed), "--binary", str(self.model), "--out", str(results)])
        self.assertEqual(code, 1)
        self.assertIn("--force", err)

    def test_missing_results_are_counted(self):
        results = self.dir / "partial.jsonl"
        write_jsonl(results, [{"id": "t-01", "output": "Hà Nội"}])
        code, out, _ = call(["report", str(self.seed), str(results), "--quiet"])
        self.assertEqual(code, 0)
        self.assertIn("5 without a result", out)
        self.assertIn("auto-scored:  1/1 (100.0%) strict", out)

    def test_results_from_another_seed_are_flagged(self):
        # No `_meta` line and no seed argument: scored against the shipped
        # seed, whose ids these are not, so the report says so.
        results = self.dir / "other.jsonl"
        write_jsonl(results, [{"id": "t-01", "output": "Hà Nội"}, {"id": "t-02", "output": "x"}])
        code, _, err = call(["report", str(results), "--quiet"])
        self.assertEqual(code, 0)
        self.assertIn("2 result(s) for ids not in", err)
        self.assertIn("t-01, t-02", err)


if __name__ == "__main__":
    unittest.main()
