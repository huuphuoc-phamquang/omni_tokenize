import json

from omni_tokenize.eval.results import load_records, mcnemar_exact_p, paired_compare, qid, summarize


def rec(method, q, correct, error=None, **kw):
    return {"method": method, "qid": q, "video": f"{q}.mp4", "correct": correct, "error": error,
            "retained_av_ratio": 0.4, "n_input_tokens": 100, "gen_seconds": 1.0, "peak_mem_gb": 1.0,
            "has_audio": True, "problem_type": "x", **kw}


def test_qid_falls_back_to_video():
    assert qid({"video": "a.mp4"}) == "a.mp4"
    assert qid({"qid": "q1", "video": "a.mp4"}) == "q1"


def test_mcnemar_exact():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert abs(mcnemar_exact_p(0, 5) - 2 / 32) < 1e-12  # two-sided: 2 * (1/2)^5


def test_paired_compare_counts_discordant_pairs():
    recs = [rec("a", "q1", True), rec("a", "q2", False), rec("a", "q3", True),
            rec("b", "q1", True), rec("b", "q2", True), rec("b", "q3", False), rec("b", "q4", True)]
    c = paired_compare(recs, "a", "b")
    assert c["n_paired"] == 3  # q4 only in b
    assert (c["base_only_correct"], c["other_only_correct"]) == (1, 1)
    assert c["diff"] == 0 and c["mcnemar_p"] == 1.0


def test_load_records_prefers_non_error(tmp_path):
    lines = [rec("a", "q1", False, error="OOM"), rec("a", "q1", True), "{cut off"]
    with open(tmp_path / "tag__a__shard0.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(l if isinstance(l, str) else json.dumps(l) for l in lines) + "\n")
    recs = load_records([str(tmp_path)], "tag")
    assert len(recs) == 1 and recs[0]["correct"] and recs[0]["error"] is None


def test_summarize_counts_errors_as_wrong():
    rows, by_type = summarize([rec("a", "q1", True), rec("a", "q2", False, error="OOM")])
    assert rows[0]["n_errors"] == 1 and rows[0]["accuracy"] == 0.5 and rows[0]["accuracy_no_errors"] == 1.0
    assert by_type == [{"method": "a", "problem_type": "x", "n": 2, "accuracy": 0.5}]
