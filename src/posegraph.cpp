#include "posegraph.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace pg {

void edge_error(const Vec3& xi, const Vec3& xj, const Vec3& z, Vec3& e, Mat3* A, Mat3* B) {
  const double ci = std::cos(xi[2]), si = std::sin(xi[2]);
  const double cz = std::cos(z[2]), sz = std::sin(z[2]);
  Eigen::Matrix2d RiT, RzT, dRiT;
  RiT << ci, si, -si, ci;
  RzT << cz, sz, -sz, cz;
  dRiT << -si, ci, -ci, -si;                       // d(Ri^T)/dth_i
  const Eigen::Vector2d dt = xj.head<2>() - xi.head<2>();
  e.head<2>() = RzT * (RiT * dt - z.head<2>());
  e[2] = wrap(xj[2] - xi[2] - z[2]);
  if (A) {
    A->setZero();
    A->block<2, 2>(0, 0) = -RzT * RiT;
    A->block<2, 1>(0, 2) = RzT * dRiT * dt;
    (*A)(2, 2) = -1;
  }
  if (B) {
    B->setZero();
    B->block<2, 2>(0, 0) = RzT * RiT;
    (*B)(2, 2) = 1;
  }
}

double kernel_weight(Kernel k, double p, double s) {
  switch (k) {
    case Kernel::None: return 1.0;
    case Kernel::Huber: { const double r = std::sqrt(s); return r <= p ? 1.0 : p / r; }
    case Kernel::DCS: { const double w = 2 * p / (p + s); return w >= 1.0 ? 1.0 : w * w; }
  }
  return 1.0;
}

double chi2(const std::vector<Vec3>& x, const std::vector<Edge>& edges) {
  double s = 0; Vec3 e;
  for (const auto& ed : edges) { edge_error(x[ed.i], x[ed.j], ed.z, e); s += e.dot(ed.info * e); }
  return s;
}

static double robust_cost(const std::vector<Vec3>& x, const std::vector<Edge>& edges, const Options& o) {
  if (o.kernel == Kernel::None) return chi2(x, edges);
  double s = 0; Vec3 e;
  for (const auto& ed : edges) {
    edge_error(x[ed.i], x[ed.j], ed.z, e);
    const double c = e.dot(ed.info * e);
    if (o.kernel == Kernel::Huber) { const double r = std::sqrt(c), p = o.kernel_param; s += r <= p ? c : 2 * p * r - p * p; }
    else { const double p = o.kernel_param; s += c <= p ? c : p * (3 * c - p) / (p + c); }   // DCS cost
  }
  return s;
}

Result optimize(std::vector<Vec3>& x, const std::vector<Edge>& edges, const Options& opt, int fixed) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  auto since = [&] { return std::chrono::duration<double>(clock::now() - t0).count(); };
  const int n = static_cast<int>(x.size());
  auto col = [&](int id) { return id == fixed ? -1 : 3 * (id < fixed ? id : id - 1); };
  const int dim = 3 * (n - 1);

  Result res;
  res.chi2_initial = chi2(x, edges);
  double cost = robust_cost(x, edges, opt), lambda = opt.levenberg ? opt.lambda0 : 0.0;
  res.log.push_back({res.chi2_initial, lambda, since()});

  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
  bool analyzed = false;
  std::vector<Eigen::Triplet<double>> trip;
  trip.reserve(edges.size() * 24 + dim);
  Eigen::VectorXd b(dim), diag(dim);

  for (int it = 0; it < opt.max_iters; ++it) {
    trip.clear(); b.setZero(); diag.setZero();
    Vec3 e; Mat3 A, B;
    for (const auto& ed : edges) {
      edge_error(x[ed.i], x[ed.j], ed.z, e, &A, &B);
      const double w = kernel_weight(opt.kernel, opt.kernel_param, e.dot(ed.info * e));
      const Mat3 W = w * ed.info;
      const int ci = col(ed.i), cj = col(ed.j);
      const Mat3 AtW = A.transpose() * W, BtW = B.transpose() * W;
      // Lower triangle only: SimplicialLDLT reads the lower part.
      auto add = [&](int r0, int c0, const Mat3& M, bool diagBlock) {
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) {
            if (diagBlock && c > r) continue;
            trip.emplace_back(r0 + r, c0 + c, M(r, c));
          }
      };
      if (ci >= 0) { const Mat3 H = AtW * A; add(ci, ci, H, true); b.segment<3>(ci) -= AtW * e; for (int k = 0; k < 3; ++k) diag[ci + k] += H(k, k); }
      if (cj >= 0) { const Mat3 H = BtW * B; add(cj, cj, H, true); b.segment<3>(cj) -= BtW * e; for (int k = 0; k < 3; ++k) diag[cj + k] += H(k, k); }
      if (ci >= 0 && cj >= 0) {
        if (ci > cj) add(ci, cj, AtW * B, false); else add(cj, ci, BtW * A, false);
      }
    }
    bool stepped = false;
    for (int tries = 0; tries < 10 && !stepped; ++tries) {
      auto t = trip;
      for (int k = 0; k < dim; ++k) t.emplace_back(k, k, lambda * diag[k] + 1e-12);   // keeps the pattern the same every time
      Eigen::SparseMatrix<double> H(dim, dim);
      H.setFromTriplets(t.begin(), t.end());
      if (!analyzed) { solver.analyzePattern(H); analyzed = true; }
      solver.factorize(H);
      if (solver.info() != Eigen::Success) { lambda = std::max(lambda * 10, 1e-6); continue; }
      const Eigen::VectorXd dx = solver.solve(b);
      std::vector<Vec3> trial = x;
      for (int id = 0; id < n; ++id) {
        const int c = col(id);
        if (c < 0) continue;
        trial[id] += dx.segment<3>(c);
        trial[id][2] = wrap(trial[id][2]);
      }
      const double c2 = robust_cost(trial, edges, opt);
      if (!opt.levenberg || c2 < cost) {
        const double gain = (cost - c2) / std::max(cost, 1e-300);
        x.swap(trial); cost = c2; stepped = true;
        if (opt.levenberg) lambda = std::max(lambda / 10, 1e-9);
        res.iterations = it + 1;
        res.log.push_back({chi2(x, edges), lambda, since()});
        if (std::abs(gain) < opt.rel_tol) { res.converged = true; }
      } else {
        lambda = std::max(lambda * 10, 1e-6);
      }
    }
    if (!stepped) { res.converged = true; break; }   // no better step found: at a minimum
    if (res.converged) break;
  }
  res.chi2_final = chi2(x, edges);
  res.seconds = since();
  return res;
}

// File format (written by scripts/export.py):
//   POSE id x y theta
//   EDGE i j dx dy dtheta i11 i12 i13 i22 i23 i33
bool load(const std::string& path, std::vector<Vec3>& poses, std::vector<Edge>& edges) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line, tag;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    if (!(s >> tag)) continue;
    if (tag == "POSE") {
      int id; Vec3 p; s >> id >> p[0] >> p[1] >> p[2];
      if (id >= static_cast<int>(poses.size())) poses.resize(id + 1, Vec3::Zero());
      poses[id] = p;
    } else if (tag == "EDGE") {
      Edge e; double a, b, c, d, g, h;
      s >> e.i >> e.j >> e.z[0] >> e.z[1] >> e.z[2] >> a >> b >> c >> d >> g >> h;
      e.info << a, b, c, b, d, g, c, g, h;
      edges.push_back(e);
    }
  }
  return !poses.empty();
}

bool save_poses(const std::string& path, const std::vector<Vec3>& poses) {
  std::ofstream f(path);
  if (!f) return false;
  f << std::setprecision(12);
  for (size_t i = 0; i < poses.size(); ++i) f << i << ' ' << poses[i][0] << ' ' << poses[i][1] << ' ' << poses[i][2] << '\n';
  return true;
}

}  // namespace pg
