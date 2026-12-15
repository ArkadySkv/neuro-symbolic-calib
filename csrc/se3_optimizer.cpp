#include <torch/extension.h>
#include <cmath>
#include <vector>

std::vector<torch::Tensor> se3_damped_gn_step(
    torch::Tensor J,
    torch::Tensor r,
    torch::Tensor w,
    torch::Tensor xi,
    torch::Tensor xi_prior,
    torch::Tensor lambda_prior,
    double damping
) {
    TORCH_CHECK(J.dim() == 2 && J.size(1) == 6, "J must have shape (N, 6)");
    auto opts = J.options();

    // 1 step: Assemble Gauss-Newton Hessian H = J^T W J + Lambda_0 and gradient g
    torch::Tensor Jw = J * w.unsqueeze(1);
    torch::Tensor H = torch::matmul(J.transpose(0, 1), Jw) + lambda_prior;
    torch::Tensor diag_H = torch::diag(torch::diag(H)).clamp_min(1e-6);
    torch::Tensor H_damped = H + damping * diag_H;

    torch::Tensor g = -torch::mv(J.transpose(0, 1), w * r) - torch::mv(lambda_prior, xi - xi_prior);

    // 2 step: Solve damped linear system via Cholesky factorization
    auto chol_out = at::linalg_cholesky_ex(H_damped, false, false);
    torch::Tensor L = std::get<0>(chol_out);
    int64_t info = std::get<1>(chol_out).item<int64_t>();
    torch::Tensor delta_xi = (info == 0)
        ? torch::cholesky_solve(g.unsqueeze(1), L, /*upper=*/false).squeeze(1)
        : torch::linalg_solve(H_damped, g.unsqueeze(1), /*left=*/true).squeeze(1);

    // 3 step: Exact closed-form SE(3) exponential map exp(delta_xi^)
    torch::Tensor d_cpu = delta_xi.to(torch::kCPU, torch::kDouble).contiguous();
    const double* d = d_cpu.data_ptr<double>();
    double vx = d[0], vy = d[1], vz = d[2];
    double wx = d[3], wy = d[4], wz = d[5];

    double theta = std::sqrt(wx * wx + wy * wy + wz * wz);
    double A = 1.0, B = 0.5, C = 1.0 / 6.0;
    if (theta > 1e-6) {
        double s = std::sin(theta);
        double c = std::cos(theta);
        double t2 = theta * theta;
        A = s / theta;
        B = (1.0 - c) / t2;
        C = (1.0 - A) / t2;
    }

    // Skew-symmetric W and W^2
    double W[3][3] = {{0.0, -wz, wy}, {wz, 0.0, -wx}, {-wy, wx, 0.0}};
    double W2[3][3] = {
        {-wy*wy - wz*wz, wx*wy, wx*wz},
        {wx*wy, -wx*wx - wz*wz, wy*wz},
        {wx*wz, wy*wz, -wx*wx - wy*wy}
    };

    torch::Tensor dT = torch::eye(4, torch::kDouble);
    auto T_acc = dT.accessor<double, 2>();
    double v[3] = {vx, vy, vz};

    for (int i = 0; i < 3; ++i) {
        double ti = 0.0;
        for (int j = 0; j < 3; ++j) {
            double eye_ij = (i == j) ? 1.0 : 0.0;
            T_acc[i][j] = eye_ij + A * W[i][j] + B * W2[i][j];
            double V_ij = eye_ij + B * W[i][j] + C * W2[i][j];
            ti += V_ij * v[j];
        }
        T_acc[i][3] = ti;
    }

    return {delta_xi, dT.to(opts), H};
}
