"""The C++ optimizer must reach the same cost as GTSAM on the small sample graph."""
import os, sys, json, subprocess, numpy as np, pytest
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
gtsam = pytest.importorskip("gtsam")
import bench


@pytest.mark.parametrize("args", [[], ["--gn"]])
def test_same_cost_as_gtsam_on_w100(tmp_path, args):
    graph, initial, poses0, edges = bench.load("w100.graph")
    prob = str(tmp_path / "p.txt"); bench.write_problem(prob, poses0, edges)
    r, p = bench.run_cpp(prob, str(tmp_path / "o.txt"), *args, repeat=1)
    _, pg = bench.run_gtsam(graph, initial, poses0, "lm", repeat=1)
    mine, ref = 2 * graph.error(bench.to_values(p)), 2 * graph.error(bench.to_values(pg))
    assert mine == pytest.approx(ref, rel=1e-6)
    assert np.abs(p[:, :2] - pg[:, :2]).max() < 1e-3
    assert np.allclose(p[0], poses0[0])          # the fixed pose did not move


def test_problem_file_round_trip(tmp_path):
    graph, initial, poses0, edges = bench.load("w100.graph")
    prob = str(tmp_path / "p.txt"); bench.write_problem(prob, poses0, edges)
    r = json.loads(subprocess.run([bench.BIN, prob, str(tmp_path / "o.txt"), "--iters", "0"], capture_output=True, text=True, check=True).stdout)
    assert r["poses"] == len(poses0) and r["edges"] == len(edges)
    # GTSAM measures the pose error in slightly different coordinates, so away from the optimum the two counts differ a little.
    assert r["chi2_initial"] == pytest.approx(2 * graph.error(initial), rel=0.03)


def test_align_error_is_zero_for_a_rotated_copy():
    rng = np.random.default_rng(0); a = rng.normal(size=(50, 3)); c, s = np.cos(0.7), np.sin(0.7)
    b = a.copy(); b[:, :2] = a[:, :2] @ np.array([[c, s], [-s, c]]) + [3, -2]
    assert bench.ate(a, b) < 1e-9
