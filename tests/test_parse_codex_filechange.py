"""Suite for parse_codex.py's patch reading: FileChange items and patch_apply_end."""
import json
import os
import tempfile

import _util

_PC = _util.load(os.path.join(_util.SCRIPTS, "parse_codex.py"))


def _write(tmpdir, name, records):
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def _events(path):
    evs = _PC.extract_events([path])
    _PC.backfill_models(evs)
    _PC.link_pairs(evs)
    return evs


def _file_change_line(ts, item_id, status, changes):
    return {"timestamp": ts, "type": "event_msg",
            "payload": {"type": "item_completed", "thread_id": "th1",
                        "turn_id": "t1",
                        "item": {"type": "FileChange", "id": item_id,
                                 "changes": changes, "status": status,
                                 "stdout": "", "stderr": ""}}}


def test_file_change_items_report_as_patches():
    """Codex code mode records patches as item_completed FileChange items."""
    args = _PC.argparse.Namespace(with_source=False, full=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, "rollout-fc.jsonl", [
            _file_change_line("2026-08-05T10:00:01.000Z", "exec-1", "completed", {
                "/workspace/toy/new.txt": {"type": "add", "content": "hi\n"},
                "/workspace/toy/old.txt": {
                    "type": "update", "move_path": None,
                    "unified_diff": "@@ -1 +1 @@\n-a\n+b\n"}}),
            _file_change_line("2026-08-05T10:00:02.000Z", "exec-2", "failed", {
                "/workspace/toy/gone.txt": {"type": "delete", "content": "x\n"},
                "/workspace/toy/bad.txt": {
                    "type": "update", "unified_diff": "@@ -1 +1 @@\n-c\n+d\n"}}),
            # A started item is not yet a patch.
            {"timestamp": "2026-08-05T10:00:00.000Z", "type": "event_msg",
             "payload": {"type": "item_started", "item": {
                 "type": "FileChange", "id": "exec-1",
                 "changes": {"/workspace/toy/early.txt": {"type": "add"}}}}},
        ])
        evs = _events(path)
        patches = [e for e in evs if e["kind"] == "patch"]
        assert [e["ok"] for e in patches] == [True, False]
        assert [(e["call_id"], e["turn_id"]) for e in patches] == [
            ("exec-1", "t1"), ("exec-2", "t1")]
        outs = {}
        for name in ("files", "writes", "edits"):
            lines = []
            getattr(_PC, "mode_" + name)(evs, args, lines.append)
            outs[name] = "\n".join(lines)
    assert "no patched files" not in outs["files"], outs["files"]
    assert "4 distinct paths" in outs["files"], outs["files"]
    assert "early.txt" not in outs["files"], outs["files"]
    assert "ADD  /workspace/toy/new.txt" in outs["writes"], outs["writes"]
    assert "1 file creations" in outs["writes"], outs["writes"]
    assert "[PATCH FAILED]" not in outs["writes"], outs["writes"]
    assert "UPDATE  /workspace/toy/old.txt  (+1/-1)" in outs["edits"], outs["edits"]
    assert "+b" in outs["edits"], outs["edits"]
    assert "DELETE  /workspace/toy/gone.txt  (+0/-0)  [PATCH FAILED]" in outs["edits"], \
        outs["edits"]
    assert "UPDATE  /workspace/toy/bad.txt  (+1/-1)  [PATCH FAILED]" in outs["edits"], \
        outs["edits"]
    assert "3 file edits/deletes" in outs["edits"], outs["edits"]
    return 0


def test_file_change_items_tolerate_missing_or_malformed_changes():
    """A FileChange item without a usable `changes` dict has no paths, no crash."""
    args = _PC.argparse.Namespace(with_source=False, full=False)
    no_changes = _file_change_line(
        "2026-08-05T10:00:01.000Z", "exec-1", "completed", None)
    del no_changes["payload"]["item"]["changes"]
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, "rollout-fc-bad.jsonl", [
            no_changes,
            _file_change_line("2026-08-05T10:00:02.000Z", "exec-2", "completed",
                              ["not", "a", "dict"]),
            _file_change_line("2026-08-05T10:00:03.000Z", "exec-3", "completed",
                              {"/workspace/toy/odd.txt": "not-a-dict"}),
        ])
        evs = _events(path)
        patches = [e for e in evs if e["kind"] == "patch"]
        assert [e["call_id"] for e in patches] == ["exec-1", "exec-2", "exec-3"]
        assert [e["paths"] for e in patches] == [
            [], [], ["/workspace/toy/odd.txt"]]
        lines = []
        _PC.mode_files(evs, args, lines.append)
        edits = []
        _PC.mode_edits(evs, args, edits.append)
    # A non-dict change value is counted as kind "?" and is not an edit.
    assert "%-70s %s" % ("/workspace/toy/odd.txt", "? x1") in lines, lines
    assert "0 file edits/deletes" in "\n".join(edits), edits
    return 0


def test_patch_apply_end_still_reports_as_a_patch():
    args = _PC.argparse.Namespace(with_source=False, full=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, "rollout-pae.jsonl", [
            {"timestamp": "2026-08-05T10:00:01.000Z", "type": "event_msg",
             "payload": {"type": "patch_apply_end", "call_id": "c1",
                         "turn_id": "t1", "success": False, "stderr": "boom",
                         "changes": {"/workspace/toy/a.txt": {
                             "type": "update",
                             "unified_diff": "@@ -1 +1 @@\n-a\n+b\n"}}}},
        ])
        lines = []
        _PC.mode_edits(_events(path), args, lines.append)
    text = "\n".join(lines)
    assert "UPDATE  /workspace/toy/a.txt  (+1/-1)  [PATCH FAILED]" in text, text
    return 0


def main():
    tests = (test_file_change_items_report_as_patches,
             test_file_change_items_tolerate_missing_or_malformed_changes,
             test_patch_apply_end_still_reports_as_a_patch)
    failed = 0
    for fn in tests:
        rc = fn()
        print("  %s  %s" % ("FAIL" if rc else "PASS", fn.__name__))
        failed += bool(rc)
    print("\n%d/%d passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
