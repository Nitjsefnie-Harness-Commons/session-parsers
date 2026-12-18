"""Suite for parse_codex.py's patch reading: FileChange items and patch_apply_end."""
import json
import os

import _util

_PC = _util.load(os.path.join(_util.SCRIPTS, "parse_codex.py"))
_ARGS = _PC.argparse.Namespace(with_source=False, full=False)


def _events(tmpdir, records):
    path = os.path.join(tmpdir, "rollout.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    evs = _PC.extract_events([path])
    _PC.backfill_models(evs)
    _PC.link_pairs(evs)
    return evs


def _mode(name, evs):
    lines = []
    getattr(_PC, "mode_" + name)(evs, _ARGS, lines.append)
    return lines


def _file_change_line(second, item_id, status, changes):
    return {"timestamp": f"2026-08-05T10:00:0{second}.000Z", "type": "event_msg",
            "payload": {"type": "item_completed", "thread_id": "th1",
                        "turn_id": "t1",
                        "item": {"type": "FileChange", "id": item_id,
                                 "changes": changes, "status": status,
                                 "stdout": "", "stderr": ""}}}


def test_file_change_items_report_as_patches(tmp):
    """Codex code mode records patches as item_completed FileChange items."""
    evs = _events(tmp, [
        _file_change_line(1, "exec-1", "completed", {
            "/workspace/toy/new.txt": {"type": "add", "content": "hi\n"},
            "/workspace/toy/old.txt": {
                "type": "update", "move_path": None,
                "unified_diff": "@@ -1 +1 @@\n-a\n+b\n"}}),
        _file_change_line(2, "exec-2", "failed", {
            "/workspace/toy/gone.txt": {"type": "delete", "content": "x\n"},
            "/workspace/toy/bad.txt": {
                "type": "update", "unified_diff": "@@ -1 +1 @@\n-c\n+d\n"}}),
        # A started item is not yet a patch.
        {"timestamp": "2026-08-05T10:00:00.000Z", "type": "event_msg",
         "payload": {"type": "item_started", "item": {
             "type": "FileChange", "id": "exec-1",
             "changes": {"/workspace/toy/early.txt": {"type": "add"}}}}},
    ])
    patches = [e for e in evs if e["kind"] == "patch"]
    assert [e["ok"] for e in patches] == [True, False]
    assert [(e["call_id"], e["turn_id"]) for e in patches] == [
        ("exec-1", "t1"), ("exec-2", "t1")]
    files, writes, edits = ("\n".join(_mode(m, evs)) for m in ("files", "writes", "edits"))
    assert "no patched files" not in files and "early.txt" not in files, files
    assert "4 distinct paths" in files, files
    assert "ADD  /workspace/toy/new.txt" in writes, writes
    assert "1 file creations" in writes and "[PATCH FAILED]" not in writes, writes
    for needle in ("UPDATE  /workspace/toy/old.txt  (+1/-1)", "+b",
                   "DELETE  /workspace/toy/gone.txt  (+0/-0)  [PATCH FAILED]",
                   "UPDATE  /workspace/toy/bad.txt  (+0/-0)  [PATCH FAILED]",
                   "3 file edits/deletes"):
        assert needle in edits, edits


def test_file_change_items_tolerate_missing_or_malformed_changes(tmp):
    """A FileChange item without a usable `changes` dict has no paths, no crash."""
    no_changes = _file_change_line(1, "exec-1", "completed", None)
    del no_changes["payload"]["item"]["changes"]
    evs = _events(tmp, [
        no_changes,
        _file_change_line(2, "exec-2", "completed", ["not", "a", "dict"]),
        _file_change_line(3, "exec-3", "completed",
                          {"/workspace/toy/odd.txt": "not-a-dict"}),
    ])
    patches = [e for e in evs if e["kind"] == "patch"]
    assert [e["call_id"] for e in patches] == ["exec-1", "exec-2", "exec-3"]
    assert [e["paths"] for e in patches] == [[], [], ["/workspace/toy/odd.txt"]]
    # A non-dict change value is counted as kind "?" and is not an edit.
    lines = _mode("files", evs)
    assert "%-70s %s" % ("/workspace/toy/odd.txt", "? x1") in lines, lines
    assert "0 file edits/deletes" in "\n".join(_mode("edits", evs))


def test_patch_rows_count_their_own_change_and_zero_a_failed_patch(tmp):
    diff = "@@ -1 +1 @@\n-a\n+b\n"
    evs = _events(tmp, [
        {"timestamp": "2026-08-05T10:00:01.000Z", "type": "event_msg",
         "payload": {"type": "patch_apply_end", "call_id": call_id,
                     "turn_id": "t1", "success": ok, "changes": changes}}
        for call_id, ok, changes in (
            ("p1", True, {"/w/new.txt": {"type": "add", "content": "1\n2\n3\n"},
                          "/w/old.txt": {"type": "delete", "content": "x\ny\n"},
                          "/w/mod.txt": {"type": "update",
                                         "unified_diff": "--- a\n+++ b\n" + diff},
                          "/w/ren.txt": {"type": "update"}}),
            ("p2", False, {"/w/bad.txt": {"type": "update", "unified_diff": diff}}))])
    assert "ADD  /w/new.txt  (+3/-0)" in "\n".join(_mode("writes", evs))
    text = "\n".join(_mode("edits", evs)) + "\n"
    for row in ("UPDATE  /w/mod.txt  (+1/-1)\n", "DELETE  /w/old.txt  (+0/-2)\n",
                "UPDATE  /w/ren.txt  (+0/-0)\n",
                "UPDATE  /w/bad.txt  (+0/-0)  [PATCH FAILED]\n@@ -1 +1 @@"):
        assert row in text, (row, text)
