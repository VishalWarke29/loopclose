"""Benchmark the C++ optimizer on GTSAM's sample pose graphs, with GTSAM itself as the reference.

Both solvers get the same problem (exported from GTSAM's own parser) and both answers are scored by
GTSAM's cost function, so the comparison does not depend on this project's code being right.
"""
import json, os, subprocess, sys, time
import numpy as np, gtsam

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(gtsam.__file__), "Data")
BIN = os.path.join(HERE, "build", "posegraph")
OUT = os.path.join(HERE, "out")


def load(name):
    graph, initial = gtsam.load2D(os.path.join(DATA, name))
    edges = []
    for k in range(graph.size()):
        f = graph.at(k)
        i, j = f.keys()
        z = f.measured()
        R = f.noiseModel().R()
        edges.append((i, j, z.x(), z.y(), z.theta(), R.T @ R))
    ids = sorted(initial.keys())
    poses = np.array([[initial.atPose2(i).x(), initial.atPose2(i).y(), initial.atPose2(i).theta()] for i in ids])
    assert ids == list(range(len(ids)))
    return graph, initial, poses, edges


def write_problem(path, poses, edges):
    with open(path, "w") as f:
        for i, p in enumerate(poses):
            f.write("POSE %d %.17g %.17g %.17g\n" % (i, p[0], p[1], p[2]))
        for i, j, x, y, t, I in edges:
            f.write("EDGE %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n" % (i, j, x, y, t, I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2]))


def run_cpp(problem, poses_out, *args, repeat=3):
    best = None
    for _ in range(repeat):
        r = json.loads(subprocess.run([BIN, problem, poses_out, *args], capture_output=True, text=True, check=True).stdout)
        if best is None or r["seconds"] < best["seconds"]:
            best = r
    return best, np.loadtxt(poses_out)[:, 1:]


def to_values(poses):
    v = gtsam.Values()
    for i, p in enumerate(poses):
        v.insert(i, gtsam.Pose2(*p))
    return v


def run_gtsam(graph, initial, poses0, kind, repeat=3):
    g = gtsam.NonlinearFactorGraph(graph)
    g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(*poses0[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(3, 1e-6))))
    best = None
    for _ in range(repeat):
        t = time.perf_counter()
        if kind == "lm":
            opt = gtsam.LevenbergMarquardtOptimizer(g, initial, gtsam.LevenbergMarquardtParams())
        else:
            opt = gtsam.GaussNewtonOptimizer(g, initial, gtsam.GaussNewtonParams())
        res = opt.optimize()
        dt = time.perf_counter() - t
        if best is None or dt < best[0]:
            best = (dt, res, opt.iterations())
    dt, res, its = best
    poses = np.array([[res.atPose2(i).x(), res.atPose2(i).y(), res.atPose2(i).theta()] for i in range(len(poses0))])
    return {"seconds": dt, "iterations": int(its)}, poses


def ate(poses, truth):
    """Position RMSE against a reference set of poses, after the best rigid fit (rotation + shift, no scale)."""
    a, b = poses[:, :2], truth[:, :2]
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    return float(np.sqrt((((a - ma) @ R.T + mb - b) ** 2).sum(1).mean()))


def add_false_loops(edges, n_poses, count, rng, info):
    out = list(edges)
    for _ in range(count):
        i = int(rng.integers(0, n_poses)); j = int(rng.integers(0, n_poses))
        while abs(i - j) < 50:
            j = int(rng.integers(0, n_poses))
        out.append((i, j, float(rng.normal(0, 1)), float(rng.normal(0, 1)), float(rng.uniform(-np.pi, np.pi)), info))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {"datasets": {}, "outliers": {}, "machine": {"cpus": os.cpu_count()}, "gtsam_version": getattr(gtsam, "__version__", "?")}
    for name, label in (("w10000.graph", "city10000"), ("w20000.txt", "w20000"), ("w100.graph", "w100")):
        graph, initial, poses0, edges = load(name)
        prob = os.path.join(OUT, label + ".problem.txt"); write_problem(prob, poses0, edges)
        score = lambda p: 2 * graph.error(to_values(p))
        row = {"poses": len(poses0), "constraints": len(edges), "chi2_initial": score(poses0)}
        for tag, args in (("cpp_lm", []), ("cpp_gn", ["--gn"])):
            r, p = run_cpp(prob, os.path.join(OUT, f"{label}.{tag}.poses.txt"), *args)
            row[tag] = {"chi2": score(p), "chi2_own_count": r["chi2_final"], "iterations": r["iterations"], "seconds": r["seconds"]}
            if tag == "cpp_lm":
                best_cpp = p
        for tag in ("lm", "gn"):
            try:
                r, p = run_gtsam(graph, initial, poses0, tag)
                row["gtsam_" + tag] = {"chi2": score(p), **r}
                row["gtsam_" + tag]["rmse_to_cpp_lm_m"] = ate(p, best_cpp)
            except Exception as e:
                row["gtsam_" + tag] = {"failed": str(e)[:120]}
        if label == "city10000":
            clean = best_cpp
        report["datasets"][label] = row
        print(label, json.dumps(row), flush=True)

    # False loop closures on city10000: plain least squares against the two robust kernels.
    # Error = position RMSE against the solution of the clean graph.
    truth = clean
    graph, initial, poses0, edges = load("w10000.graph")
    info = edges[0][5]
    for count in (0, 20, 50, 100, 200):
        rng = np.random.default_rng(count)
        bad = add_false_loops(edges, len(poses0), count, rng, info)
        prob = os.path.join(OUT, f"city10000.false{count}.problem.txt"); write_problem(prob, poses0, bad)
        row = {"false_loops": count, "share_of_constraints": count / len(bad)}
        for tag, args in (("plain", []), ("huber", ["--kernel", "huber", "--param", "1.0"]), ("dcs", ["--kernel", "dcs", "--param", "1.0"])):
            r, p = run_cpp(prob, os.path.join(OUT, "tmp.poses.txt"), *args, repeat=1)
            row[tag] = {"rmse_to_clean_m": ate(p, truth), "iterations": r["iterations"], "seconds": r["seconds"]}
        report["outliers"][str(count)] = row
        print("outliers", json.dumps(row), flush=True)
        os.remove(prob)
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
