// 2D pose-graph optimizer: Gauss-Newton / Levenberg-Marquardt on SE(2) with a sparse Cholesky solve.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <string>
#include <vector>

namespace pg {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

struct Edge {
  int i, j;        // from pose i to pose j
  Vec3 z;          // measured relative pose (dx, dy, dtheta) in the frame of pose i
  Mat3 info;       // information matrix (inverse covariance)
};

enum class Kernel { None, Huber, DCS };

struct Options {
  int max_iters = 200;
  double rel_tol = 1e-9;      // stop when chi2 improves by less than this fraction
  bool levenberg = true;      // false = plain Gauss-Newton
  double lambda0 = 1e-4;
  Kernel kernel = Kernel::None;
  double kernel_param = 1.0;  // Huber threshold on sqrt(chi2), or DCS phi
};

struct IterLog { double chi2, lambda, seconds; };

struct Result {
  double chi2_initial = 0, chi2_final = 0, seconds = 0;
  int iterations = 0;
  bool converged = false;
  std::vector<IterLog> log;
};

inline double wrap(double a) {
  a = std::fmod(a + M_PI, 2 * M_PI);
  if (a < 0) a += 2 * M_PI;
  return a - M_PI;
}

// Error of one edge and its Jacobians with respect to pose i (A) and pose j (B).
// e = [ Rz^T ( Ri^T (tj - ti) - tz ) ; wrap(thj - thi - thz) ]
void edge_error(const Vec3& xi, const Vec3& xj, const Vec3& z, Vec3& e, Mat3* A = nullptr, Mat3* B = nullptr);

// Robust weight for an edge with squared error s = e^T * info * e.
double kernel_weight(Kernel k, double param, double s);

// Sum of e^T info e over all edges (no robust kernel).
double chi2(const std::vector<Vec3>& poses, const std::vector<Edge>& edges);

// Optimizes poses in place. Pose `fixed` is held still (the gauge).
Result optimize(std::vector<Vec3>& poses, const std::vector<Edge>& edges, const Options& opt, int fixed = 0);

bool load(const std::string& path, std::vector<Vec3>& poses, std::vector<Edge>& edges);
bool save_poses(const std::string& path, const std::vector<Vec3>& poses);

}  // namespace pg
