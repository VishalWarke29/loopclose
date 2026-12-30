// Usage: posegraph <problem.txt> <poses_out.txt> [--gn] [--kernel none|huber|dcs] [--param p] [--iters n]
#include "posegraph.hpp"
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 3) { std::cerr << "usage: posegraph <problem> <poses_out> [--gn] [--kernel none|huber|dcs] [--param p] [--iters n]\n"; return 2; }
  pg::Options o;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--gn")) o.levenberg = false;
    else if (!std::strcmp(argv[i], "--kernel") && i + 1 < argc) { std::string k = argv[++i]; o.kernel = k == "huber" ? pg::Kernel::Huber : k == "dcs" ? pg::Kernel::DCS : pg::Kernel::None; }
    else if (!std::strcmp(argv[i], "--param") && i + 1 < argc) o.kernel_param = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) o.max_iters = std::atoi(argv[++i]);
  }
  std::vector<pg::Vec3> poses; std::vector<pg::Edge> edges;
  if (!pg::load(argv[1], poses, edges)) { std::cerr << "cannot read " << argv[1] << "\n"; return 1; }
  const pg::Result r = pg::optimize(poses, edges, o);
  pg::save_poses(argv[2], poses);
  std::cout.precision(10);
  std::cout << "{\"poses\": " << poses.size() << ", \"edges\": " << edges.size() << ", \"chi2_initial\": " << r.chi2_initial
            << ", \"chi2_final\": " << r.chi2_final << ", \"iterations\": " << r.iterations << ", \"converged\": " << (r.converged ? "true" : "false")
            << ", \"seconds\": " << r.seconds << "}\n";
  return 0;
}
