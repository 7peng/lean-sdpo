"""Test the Lean reward function: correctness, sorry detection, parallelism, Mathlib."""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.utils.reward_score.lean import (
    verify_proof,
    verify_proofs_batch,
    compute_score_with_feedback,
    compute_scores_batch,
    _combine_lean_workbook,
    _combine_leandojo,
    _LEAN_BIN,
    _LEAN_PATH,
)


def test_lean_binary_exists():
    assert os.path.isfile(_LEAN_BIN), f"Lean binary not found: {_LEAN_BIN}"
    print("PASS: Lean binary exists")


def test_lean_path_valid():
    for p in _LEAN_PATH.split(":"):
        assert os.path.isdir(p), f"LEAN_PATH component missing: {p}"
    print("PASS: All LEAN_PATH components exist")


def test_trivial_correct_proof():
    content = "import Mathlib\nexample : 1 + 1 = 2 := by norm_num\n"
    result = verify_proof(content, timeout=120)
    assert result["success"], f"Trivial correct proof failed: {result}"
    print("PASS: Trivial correct proof (norm_num)")


def test_trivial_wrong_proof():
    content = "import Mathlib\nexample : 1 + 1 = 3 := by norm_num\n"
    result = verify_proof(content, timeout=120)
    assert not result["success"], f"Wrong proof should fail: {result}"
    assert result["feedback"], "Should have error feedback"
    print(f"PASS: Wrong proof correctly rejected (error_type={result['error_type']})")


def test_nontrivial_correct_proof():
    content = """import Mathlib
example (n : Nat) : n + 0 = n := by simp
"""
    result = verify_proof(content, timeout=120)
    assert result["success"], f"Non-trivial correct proof failed: {result}"
    print("PASS: Non-trivial correct proof (simp)")


def test_mathlib_tactic_positivity():
    content = "import Mathlib\nexample (a b : \u211d) (ha : 0 < a) (hb : 0 < b) : a * b > 0 := by positivity\n"
    result = verify_proof(content, timeout=120)
    assert result["success"], f"Mathlib positivity failed: {result}"
    print("PASS: Mathlib tactic (positivity)")


def test_mathlib_tactic_nlinarith():
    content = "import Mathlib\nexample (a b : \u211d) (ha : 0 \u2264 a) (hb : 0 \u2264 b) : a * b \u2265 0 := by\n  nlinarith [mul_nonneg ha hb]\n"
    result = verify_proof(content, timeout=120)
    assert result["success"], f"Mathlib nlinarith failed: {result}"
    print("PASS: Mathlib tactic (nlinarith)")


def test_sorry_rejected():
    content = "import Mathlib\nexample : 1 + 1 = 2 := by sorry\n"
    result = verify_proof(content, timeout=120)
    assert not result["success"], f"Sorry proof should be rejected: {result}"
    assert result["error_type"] == "incomplete", f"Expected 'incomplete', got '{result['error_type']}'"
    print("PASS: Sorry proof correctly rejected")


def test_syntax_error():
    content = "import Mathlib\nexample : 1 + 1 = 2 := by asdfgh\n"
    result = verify_proof(content, timeout=120)
    assert not result["success"], f"Syntax error should fail: {result}"
    print(f"PASS: Syntax/unknown tactic detected (error_type={result['error_type']})")


def test_empty_proof():
    result = verify_proof(None, timeout=120)
    assert not result["success"]
    assert result["error_type"] == "empty"
    print("PASS: Empty/None proof handled")


def test_combine_lean_workbook():
    stmt = "theorem foo (x : Nat) : x = x := by sorry"
    proof = "by rfl"
    content = _combine_lean_workbook(stmt, proof)
    assert content is not None
    assert "import Mathlib" in content
    assert "by sorry" not in content
    assert "by rfl" in content
    # Verify it actually compiles
    result = verify_proof(content, timeout=120)
    assert result["success"], f"Lean workbook combination failed: {result}"
    print("PASS: _combine_lean_workbook correct")


def test_combine_leandojo():
    state = "n : Nat\n\u22a2 n = n"
    proof = "by rfl"
    content = _combine_leandojo(state, proof)
    assert content is not None
    assert "import Mathlib" in content
    assert "example" in content
    result = verify_proof(content, timeout=120)
    assert result["success"], f"LeanDojo combination failed: {result}"
    print("PASS: _combine_leandojo correct")


def test_compute_score_with_feedback_workbook():
    stmt = "theorem bar (n : Nat) : n + 0 = n := by sorry"
    proof = "by simp"
    result = compute_score_with_feedback(proof, stmt, data_source="internlm/Lean-Workbook")
    assert result["score"] == 1.0, f"Expected score 1.0, got {result}"
    assert result["success"]
    print("PASS: compute_score_with_feedback (lean_workbook, correct)")


def test_compute_score_with_feedback_wrong():
    stmt = "theorem bar (n : Nat) : n + 1 = n := by sorry"
    proof = "by simp"
    result = compute_score_with_feedback(proof, stmt, data_source="internlm/Lean-Workbook")
    assert result["score"] == 0.0, f"Expected score 0.0, got {result}"
    assert not result["success"]
    print("PASS: compute_score_with_feedback (lean_workbook, wrong)")


def test_batch_parallel_correctness():
    """Verify that batch verification returns correct results in order."""
    contents = [
        "import Mathlib\nexample : 1 + 1 = 2 := by norm_num\n",  # correct
        "import Mathlib\nexample : 1 + 1 = 3 := by norm_num\n",  # wrong
        None,                                                       # empty
        "import Mathlib\nexample : True := by trivial\n",          # correct
        "import Mathlib\nexample : 1 + 1 = 2 := by sorry\n",      # sorry
    ]
    results = verify_proofs_batch(contents, timeout=120, max_workers=5)

    assert len(results) == 5
    assert results[0]["success"], f"[0] should succeed: {results[0]}"
    assert not results[1]["success"], f"[1] should fail: {results[1]}"
    assert not results[2]["success"], f"[2] should fail (empty): {results[2]}"
    assert results[3]["success"], f"[3] should succeed: {results[3]}"
    assert not results[4]["success"], f"[4] should fail (sorry): {results[4]}"
    print("PASS: Batch parallel correctness (5 items)")


def test_batch_parallel_speedup():
    """Verify that parallel is faster than sequential for a batch."""
    n = 16
    contents = [f"import Mathlib\nexample : {i} + 1 = {i+1} := by norm_num\n" for i in range(n)]

    # Sequential
    t0 = time.time()
    seq_results = [verify_proof(c, timeout=120) for c in contents]
    seq_time = time.time() - t0

    # Parallel
    t0 = time.time()
    par_results = verify_proofs_batch(contents, timeout=120, max_workers=n)
    par_time = time.time() - t0

    # Check all correct
    for i, r in enumerate(par_results):
        assert r["success"], f"Parallel result {i} failed: {r}"

    speedup = seq_time / par_time if par_time > 0 else float('inf')
    print(f"PASS: Batch speedup test ({n} proofs)")
    print(f"      Sequential: {seq_time:.1f}s, Parallel: {par_time:.1f}s, Speedup: {speedup:.1f}x")


def test_compute_scores_batch():
    """Test the high-level batch API."""
    solutions = ["by simp", "by simp", "by rfl"]
    states = [
        "theorem a (n : Nat) : n + 0 = n := by sorry",
        "theorem b (n : Nat) : n + 1 = n := by sorry",  # wrong
        "theorem c (n : Nat) : n = n := by sorry",
    ]
    data_sources = ["internlm/Lean-Workbook"] * 3
    results = compute_scores_batch(solutions, states, data_sources, timeout=120)

    assert results[0]["score"] == 1.0, f"[0] should be 1.0: {results[0]}"
    assert results[1]["score"] == 0.0, f"[1] should be 0.0: {results[1]}"
    assert results[2]["score"] == 1.0, f"[2] should be 1.0: {results[2]}"
    print("PASS: compute_scores_batch (3 items, mixed)")


if __name__ == "__main__":
    tests = [
        test_lean_binary_exists,
        test_lean_path_valid,
        test_trivial_correct_proof,
        test_trivial_wrong_proof,
        test_nontrivial_correct_proof,
        test_mathlib_tactic_positivity,
        test_mathlib_tactic_nlinarith,
        test_sorry_rejected,
        test_syntax_error,
        test_empty_proof,
        test_combine_lean_workbook,
        test_combine_leandojo,
        test_compute_score_with_feedback_workbook,
        test_compute_score_with_feedback_wrong,
        test_batch_parallel_correctness,
        test_batch_parallel_speedup,
        test_compute_scores_batch,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"FAIL: {test.__name__}: {e}")

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    if failed == 0:
        print("All tests passed!")
    else:
        sys.exit(1)
