#!/usr/bin/env python3
"""Vietnamese seed evaluation for binaries built by `aot-llm compile`.

    eval/score.py check  [SEED]                          # validate the items
    eval/score.py run    [SEED] --binary ./model [--out results.jsonl]
    eval/score.py report [SEED] RESULTS                  # score a results file

SEED defaults to eval/vi_seed.jsonl. Items whose prompt is still empty are
counted as not written yet and skipped. `run` asks the binary each written
item (greedy, chat template, `--choice` for choice items) and writes one
JSON line per item; `report` scores such a file, so outputs produced by any
other system can be scored the same way. Items scored `manual` take their
grade (0 to 1) from the `grade` field a native speaker fills in.

Matching works on normalized text: Unicode NFC, lower case, one tone-mark
placement (hòa = hoà, thủy = thuỷ, khỏe = khoẻ), collapsed spaces, no
punctuation at the ends. A second score that also ignores diacritics is
reported for diagnosis only (a model that answers "Ha Noi" knows the answer
but not the spelling); the strict score is the result.

Only the Python standard library is used (Python 3.9+).
"""

import argparse
import datetime as dt
import json
import re
import shlex
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SEED = HERE / "vi_seed.jsonl"
SCORINGS = ("exact", "contains", "choice", "manual")
FIELDS = {
    "id": str,
    "category": str,
    "prompt": str,
    "scoring": str,
    "answers": list,
    "choices": list,
    "system": str,
    "chat": bool,
    "max_tokens": int,
    "author": str,
    "reviewer": str,
    "notes": str,
}
DEFAULT_MAX_TOKENS = 128
# Huyền, sắc, ngã, hỏi, nặng as combining marks.
TONES = "̣̀́̃̉"
# Open syllables "oa", "oe", "uy" take the tone on either vowel ("hòa" in
# the older convention, "hoà" in the newer). Rewrite the older form.
OLD_TONE_PLACEMENT = re.compile(r"([òóỏõọ])([ae])(?!\w)|([ùúủũụ])(y)(?!\w)")


class SeedError(Exception):
    pass


def _tone_to_second(m):
    first, second = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
    d = unicodedata.normalize("NFD", first)
    tone = "".join(c for c in d[1:] if c in TONES)
    rest = "".join(c for c in d[1:] if c not in TONES)
    return unicodedata.normalize("NFC", d[0] + rest) + unicodedata.normalize("NFC", second + tone)


def _strip_ends(s):
    def edge(c):
        return c.isspace() or unicodedata.category(c)[0] in "PS"

    i, j = 0, len(s)
    while i < j and edge(s[i]):
        i += 1
    while j > i and edge(s[j - 1]):
        j -= 1
    return s[i:j]


def norm(s):
    """Text for strict matching: NFC, lower case, one tone placement,
    single spaces, no punctuation or symbols at the ends."""
    s = unicodedata.normalize("NFC", unicodedata.normalize("NFC", s).casefold())
    s = OLD_TONE_PLACEMENT.sub(_tone_to_second, s)
    return _strip_ends(re.sub(r"\s+", " ", s))


def plain(s):
    """`norm` without any diacritics (đ -> d): for the diagnostic score."""
    d = unicodedata.normalize("NFD", norm(s))
    return unicodedata.normalize("NFC", "".join(c for c in d if unicodedata.category(c) != "Mn")).replace("đ", "d")


def matches(scoring, output, answers, fold=norm):
    out = fold(output)
    wanted = [fold(a) for a in answers]
    if scoring in ("exact", "choice"):
        return out in wanted
    if scoring == "contains":
        return any(a and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", out) for a in wanted)
    raise ValueError(scoring)


def is_written(item):
    return bool(item.get("prompt", "").strip())


def check_item(item):
    """Problems with one item (empty list when it is fine)."""
    errs = []
    for k, v in item.items():
        if k not in FIELDS:
            errs.append(f"unknown field {k!r} (known: {', '.join(FIELDS)})")
        elif not isinstance(v, FIELDS[k]) or (FIELDS[k] is int and isinstance(v, bool)):
            errs.append(f"{k} must be a {FIELDS[k].__name__}")
        elif FIELDS[k] is list and not all(isinstance(x, str) for x in v):
            errs.append(f"{k} must be a list of strings")
    if errs or not is_written(item):
        return errs
    for k in ("prompt", "system", "answers", "choices"):
        texts = item.get(k, [])
        for t in texts if isinstance(texts, list) else [texts]:
            if unicodedata.normalize("NFC", t) != t:
                errs.append(f"{k} is not in Unicode NFC (save it as 'Unicode dựng sẵn', not 'Unicode tổ hợp'): {t!r}")
    scoring = item.get("scoring", "")
    answers = item.get("answers", [])
    if scoring not in SCORINGS:
        errs.append(f"scoring must be one of {', '.join(SCORINGS)}, not {scoring!r}")
    elif scoring in ("exact", "contains") and not [a for a in answers if norm(a)]:
        errs.append(f"scoring {scoring!r} needs at least one non-empty answer")
    elif scoring == "choice":
        choices = item.get("choices", [])
        normed = [norm(c) for c in choices]
        if len(choices) < 2 or len(set(normed)) != len(normed) or not all(normed):
            errs.append("scoring 'choice' needs two or more distinct, non-empty choices")
        if not answers or any(norm(a) not in normed for a in answers):
            errs.append("scoring 'choice' needs answers that are among the choices")
    if "max_tokens" in item and not 1 <= item["max_tokens"] <= 4096:
        errs.append("max_tokens must be between 1 and 4096")
    return errs


def load_seed(path):
    """(items, errors) of a seed file; errors name the line."""
    items, errors, seen = [], [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: not JSON: {e}")
            continue
        if not isinstance(item, dict):
            errors.append(f"line {n}: not a JSON object")
            continue
        iid = item.get("id")
        if not isinstance(iid, str) or not iid.strip():
            errors.append(f"line {n}: missing id")
        elif iid in seen:
            errors.append(f"line {n}: duplicate id {iid!r}")
        seen.add(iid)
        errors += [f"line {n} ({iid}): {e}" for e in check_item(item)]
        items.append(item)
    return items, errors


def load_valid_seed(path):
    items, errors = load_seed(path)
    if errors:
        raise SeedError(f"{path} has {len(errors)} problem(s); run `eval/score.py check` for the list")
    return items


def cmd_check(a):
    items, errors = load_seed(a.seed)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    written = [i for i in items if is_written(i)]
    by = {s: sum(1 for i in written if i.get("scoring") == s) for s in SCORINGS}
    print(f"{a.seed}: {len(items)} items, {len(written)} written, {len(items) - len(written)} not written yet"
          + (" (" + ", ".join(f"{k} {v}" for k, v in by.items() if v) + ")" if written else ""))
    if errors:
        return 1
    if a.require_complete and len(written) < len(items):
        print(f"error: {len(items) - len(written)} item(s) have no prompt yet", file=sys.stderr)
        return 1
    return 0


def item_args(item, raw):
    args = []
    if item.get("chat", True) and not raw:
        args.append("--chat")
        if item.get("system"):
            args += ["--system", item["system"]]
    args += ["--prompt", item["prompt"], "-n", str(item.get("max_tokens", DEFAULT_MAX_TOKENS)), "--temp", "0", "-q"]
    if item.get("scoring") == "choice":
        for c in item["choices"]:
            args += ["--choice", c]
    return args


def cmd_run(a):
    items = [i for i in load_valid_seed(a.seed) if is_written(i)]
    out = Path(a.out) if a.out else HERE / "results" / f"{Path(a.binary).name}.jsonl"
    if out.exists() and not a.force:
        raise SeedError(f"{out} exists (it may hold human grades); pass --force to overwrite or choose --out")
    if not items:
        print(f"{a.seed}: no written items yet; nothing to run", file=sys.stderr)
        return 0
    prefix = shlex.split(a.runner) + [str(Path(a.binary).resolve())]
    extra = (["-t", str(a.threads)] if a.threads else []) + shlex.split(a.extra)
    meta = {"_meta": {"binary": str(a.binary), "runner": a.runner, "seed": str(a.seed), "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "raw": a.raw}}
    records = []
    for k, item in enumerate(items, 1):
        t0 = time.monotonic()
        try:
            p = subprocess.run(prefix + item_args(item, a.raw) + extra, capture_output=True, timeout=a.timeout)
            output, code, err = p.stdout.decode("utf-8", "replace").rstrip("\n"), p.returncode, p.stderr.decode("utf-8", "replace").strip()
        except subprocess.TimeoutExpired:
            output, code, err = "", None, f"timed out after {a.timeout} s"
        rec = {"id": item["id"], "output": output, "seconds": round(time.monotonic() - t0, 3)}
        if code != 0:
            rec["error"] = err[-500:] or f"exit status {code}"
        if item["scoring"] == "manual":
            rec["grade"] = None
        records.append(rec)
        print(f"[{k}/{len(items)}] {item['id']}: {'ERROR ' + rec['error'] if 'error' in rec else output[:80]!r}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [meta] + records), encoding="utf-8")
    print(f"wrote {out}", file=sys.stderr)
    if all("error" in r for r in records):
        # A setup problem, not a score: do not print 0% as if the model had answered.
        raise SeedError(f"every item failed to run, so there is nothing to score; first error: {records[0]['error']}"
                        + (" (a model without a chat template needs --raw)" if "chat template" in records[0]["error"] else ""))
    return cmd_report(argparse.Namespace(seed=a.seed, results=str(out), json=None, quiet=False))


def load_results(path, meta=None):
    """Results by id; the `_meta` line, if any, goes into `meta`."""
    res = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if "_meta" in r:
            if meta is not None and isinstance(r["_meta"], dict):
                meta.update(r["_meta"])
            continue
        if not isinstance(r.get("id"), str) or not isinstance(r.get("output", ""), str):
            raise SeedError(f"{path} line {n}: needs a string id and output")
        res[r["id"]] = r
    return res


def score(items, results):
    """Per-item scores and the summary."""
    rows = []
    for item in items:
        if not is_written(item):
            continue
        r = results.get(item["id"])
        row = {"id": item["id"], "category": item.get("category", "") or "-", "scoring": item["scoring"], "strict": None, "plain": None}
        if r is None:
            row["status"] = "missing"
        elif "error" in r:
            row.update(status="error", strict=0.0, plain=0.0, output=r.get("output", ""), error=r["error"])
        elif item["scoring"] == "manual":
            g = r.get("grade")
            ok = isinstance(g, (int, float)) and not isinstance(g, bool) and 0 <= g <= 1
            row.update(status="graded" if ok else "ungraded", strict=float(g) if ok else None, output=r.get("output", ""))
        else:
            out = r.get("output", "")
            row.update(status="scored", output=out, strict=float(matches(item["scoring"], out, item["answers"])), plain=float(matches(item["scoring"], out, item["answers"], plain)))
        rows.append(row)
    auto = [x for x in rows if x["scoring"] != "manual" and x["strict"] is not None]
    manual = [x for x in rows if x["scoring"] == "manual" and x["strict"] is not None]
    cats = {}
    for x in auto:
        cats.setdefault(x["category"], []).append(x)
    summary = {
        "items": len(items),
        "written": len(rows),
        "not_written": len(items) - len(rows),
        "missing": sum(1 for x in rows if x["status"] == "missing"),
        "errors": sum(1 for x in rows if x["status"] == "error"),
        "auto": {"n": len(auto), "strict": sum(x["strict"] for x in auto), "ignoring_diacritics": sum(x["plain"] for x in auto)},
        "manual": {"n": sum(1 for x in rows if x["scoring"] == "manual"), "graded": len(manual), "grade_sum": sum(x["strict"] for x in manual)},
        "by_category": {c: {"n": len(xs), "strict": sum(x["strict"] for x in xs), "ignoring_diacritics": sum(x["plain"] for x in xs)} for c, xs in sorted(cats.items())},
    }
    return rows, summary


def pct(k, n):
    return f"{k:g}/{n} ({100.0 * k / n:.1f}%)" if n else "-"


def cmd_report(a):
    meta = {}
    results = load_results(a.results, meta)
    seed = a.seed
    if seed is None:
        # The seed the results were made from, when `run` recorded it and it
        # is still there; otherwise the Vietnamese seed.
        seed = meta.get("seed") if isinstance(meta.get("seed"), str) and Path(meta["seed"]).is_file() else str(DEFAULT_SEED)
    items = load_valid_seed(seed)
    stray = sorted(set(results) - {i["id"] for i in items})
    if stray:
        print(f"warning: {len(stray)} result(s) for ids not in {seed} ({', '.join(stray[:5])}{', ...' if len(stray) > 5 else ''}); "
              "pass the seed they were made from: report SEED RESULTS", file=sys.stderr)
    rows, s = score(items, results)
    def mark(x):
        if x["status"] == "graded":
            return f"{x['strict']:.1f}"
        if x["status"] in ("scored", "error"):
            return "ok" if x["strict"] == 1.0 else "--"
        return {"missing": "??", "ungraded": ".."}[x["status"]]

    if not a.quiet:
        for x in rows:
            m = mark(x)
            detail = x.get("error") or x.get("output", "")
            plain_hit = " (right without diacritics)" if x["strict"] == 0.0 and x["plain"] == 1.0 else ""
            print(f"{m:<4} {x['id']:<8} {x['scoring']:<8} {detail[:70]!r}{plain_hit}")
        print()
    print(f"items: {s['items']} ({s['written']} written, {s['not_written']} not written yet)"
          + (f", {s['missing']} without a result" if s["missing"] else "") + (f", {s['errors']} failed to run" if s["errors"] else ""))
    au, ma = s["auto"], s["manual"]
    print(f"auto-scored:  {pct(au['strict'], au['n'])} strict; {pct(au['ignoring_diacritics'], au['n'])} ignoring diacritics (diagnostic only)")
    for c, v in s["by_category"].items():
        print(f"  {c:<20} {pct(v['strict'], v['n'])}")
    print(f"manual:       {ma['graded']} of {ma['n']} graded" + (f", mean grade {ma['grade_sum'] / ma['graded']:.2f}" if ma["graded"] else ""))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": s, "items": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a seed file")
    c.add_argument("seed", nargs="?", default=str(DEFAULT_SEED))
    c.add_argument("--require-complete", action="store_true", help="also fail while items have no prompt")
    c.set_defaults(fn=cmd_check)
    r = sub.add_parser("run", help="ask a compiled model every written item, then report")
    r.add_argument("seed", nargs="?", default=str(DEFAULT_SEED))
    r.add_argument("--binary", required=True, help="model binary built by `aot-llm compile`")
    r.add_argument("--runner", default="", help="command prefix, e.g. \"qemu-aarch64\"")
    r.add_argument("--out", help="results file [default: eval/results/<binary>.jsonl]")
    r.add_argument("--force", action="store_true", help="overwrite an existing results file")
    r.add_argument("--raw", action="store_true", help="no chat template (base models)")
    r.add_argument("--threads", type=int)
    r.add_argument("--extra", default="", help="extra flags for the binary; use the = form: --extra='--kernels neon'")
    r.add_argument("--timeout", type=float, default=600, help="seconds per item [default: 600]")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="score a results file")
    p.add_argument("seed", nargs="?", help="seed file [default: the one recorded in RESULTS by `run`, else eval/vi_seed.jsonl]")
    p.add_argument("results")
    p.add_argument("--json", help="also write the scores to this file")
    p.add_argument("--quiet", action="store_true", help="summary only")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except SeedError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
