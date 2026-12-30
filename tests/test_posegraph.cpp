#include "../src/posegraph.hpp"
#include <cstdio>
#include <random>
using namespace pg;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static Vec3 between(const Vec3& a, const Vec3& b) {   // b expressed in the frame of a
  const double c = std::cos(a[2]), s = std::sin(a[2]);
  return Vec3(c * (b[0] - a[0]) + s * (b[1] - a[1]), -s * (b[0] - a[0]) + c * (b[1] - a[1]), wrap(b[2] - a[2]));
}

int main() {
  // 1. wrap keeps angles in [-pi, pi)
  CHECK(std::abs(wrap(3 * M_PI) - (-M_PI)) < 1e-12 || std::abs(wrap(3 * M_PI) - M_PI) < 1e-12);
  CHECK(std::abs(wrap(0.3) - 0.3) < 1e-12);
  CHECK(std::abs(wrap(-2 * M_PI + 0.1) - 0.1) < 1e-12);

  // 2. a perfect measurement gives zero error
  { Vec3 a(1, 2, 0.7), b(-0.5, 3, -2.9), e; edge_error(a, b, between(a, b), e); CHECK(e.norm() < 1e-12); }

  // 3. analytic Jacobians match numeric ones at 200 random points
  { std::mt19937 g(1); std::uniform_real_distribution<double> u(-3, 3);
    double worst = 0;
    for (int t = 0; t < 200; ++t) {
      Vec3 a(u(g), u(g), u(g)), b(u(g), u(g), u(g)), z(u(g), u(g), u(g) * 0.3), e, ep, em; Mat3 A, B;
      // keep the angle error away from the wrap point so the numeric derivative is valid
      z[2] = wrap(b[2] - a[2] - 0.2);
      edge_error(a, b, z, e, &A, &B);
      const double h = 1e-6;
      for (int k = 0; k < 3; ++k) {
        Vec3 d = Vec3::Zero(); d[k] = h;
        edge_error(a + d, b, z, ep); edge_error(a - d, b, z, em); worst = std::max(worst, ((ep - em) / (2 * h) - A.col(k)).cwiseAbs().maxCoeff());
        edge_error(a, b + d, z, ep); edge_error(a, b - d, z, em); worst = std::max(worst, ((ep - em) / (2 * h) - B.col(k)).cwiseAbs().maxCoeff());
      }
    }
    CHECK(worst < 1e-6); }

  // 4. noise-free graph with a bad start converges to the truth (Gauss-Newton and LM)
  for (int lm = 0; lm < 2; ++lm) {
    const int n = 60; std::vector<Vec3> truth(n), x(n); std::vector<Edge> edges;
    for (int i = 0; i < n; ++i) { const double a = 2 * M_PI * i / n; truth[i] = Vec3(5 * std::cos(a), 5 * std::sin(a), wrap(a + M_PI / 2)); }
    const Vec3 origin = truth[0];
    for (auto& p : truth) p = between(origin, p);
    for (int i = 0; i + 1 < n; ++i) edges.push_back({i, i + 1, between(truth[i], truth[i + 1]), Mat3::Identity() * 100});
    edges.push_back({n - 1, 0, between(truth[n - 1], truth[0]), Mat3::Identity() * 100});
    for (int i = 0; i < n; i += 7) edges.push_back({i, (i + 13) % n, between(truth[i], truth[(i + 13) % n]), Mat3::Identity() * 100});
    std::mt19937 g(2); std::normal_distribution<double> nd(0, 0.15);
    for (int i = 0; i < n; ++i) x[i] = i == 0 ? truth[0] : Vec3(truth[i][0] + nd(g), truth[i][1] + nd(g), wrap(truth[i][2] + nd(g) * 0.5));
    Options o; o.levenberg = lm; const Result r = optimize(x, edges, o);
    double err = 0; for (int i = 0; i < n; ++i) err = std::max(err, (x[i].head<2>() - truth[i].head<2>()).norm());
    CHECK(r.chi2_final < 1e-10); CHECK(err < 1e-6); CHECK(r.chi2_final < r.chi2_initial);
  }

  // 5. the fixed pose does not move
  { std::vector<Vec3> x = {Vec3(0, 0, 0), Vec3(1.3, 0.2, 0.1), Vec3(2.1, 1.2, 1.4)};
    std::vector<Edge> ed = {{0, 1, Vec3(1, 0, 0), Mat3::Identity()}, {1, 2, Vec3(1, 0, M_PI / 2), Mat3::Identity()}};
    optimize(x, ed, Options()); CHECK(x[0].norm() == 0); CHECK((x[1] - Vec3(1, 0, 0)).norm() < 1e-6); CHECK((x[2].head<2>() - Eigen::Vector2d(2, 0)).norm() < 1e-6); }

  // 6. kernel weights: inliers keep weight 1, outliers are down-weighted
  CHECK(kernel_weight(Kernel::None, 1, 1e6) == 1.0);
  CHECK(kernel_weight(Kernel::Huber, 2, 1.0) == 1.0); CHECK(std::abs(kernel_weight(Kernel::Huber, 2, 100.0) - 0.2) < 1e-12);
  CHECK(kernel_weight(Kernel::DCS, 1, 0.5) == 1.0); CHECK(kernel_weight(Kernel::DCS, 1, 1000.0) < 1e-5);

  // 7. one false loop closure: the robust kernel keeps the answer near the truth, plain least squares does not
  { const int n = 80; std::vector<Vec3> truth(n); std::vector<Edge> edges;
    for (int i = 0; i < n; ++i) truth[i] = Vec3(i % 20 < 10 ? i * 0.5 : i * 0.5, (i / 20) * 1.0, 0);
    for (int i = 0; i + 1 < n; ++i) edges.push_back({i, i + 1, between(truth[i], truth[i + 1]), Mat3::Identity() * 400});
    for (int i = 0; i + 20 < n; i += 5) edges.push_back({i, i + 20, between(truth[i], truth[i + 20]), Mat3::Identity() * 400});
    edges.push_back({3, 70, Vec3(0.1, 0.1, 0), Mat3::Identity() * 400});   // false: says pose 70 is next to pose 3
    auto run = [&](Kernel k) { std::vector<Vec3> x = truth; Options o; o.kernel = k; o.kernel_param = 1.0; optimize(x, edges, o);
      double e = 0; for (int i = 0; i < n; ++i) e = std::max(e, (x[i].head<2>() - truth[i].head<2>()).norm()); return e; };
    const double plain = run(Kernel::None), dcs = run(Kernel::DCS);
    CHECK(plain > 0.5); CHECK(dcs < 0.05); }

  std::printf(fails ? "%d checks failed\n" : "all checks passed\n", fails);
  return fails ? 1 : 0;
}
