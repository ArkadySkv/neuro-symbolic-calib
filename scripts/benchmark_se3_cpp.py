import time
import torch
import neuro_calib_cuda
from models.symbolic_losses import batch_exp_se3

def main():
    torch.manual_seed(42)
    N = 4096  # KITTI frame constraint count (plane + edge residuals)
    J = torch.randn(N, 6, dtype=torch.float32)
    r = torch.randn(N, dtype=torch.float32) * 0.05
    w = torch.rand(N, dtype=torch.float32) + 0.1
    xi = torch.randn(6, dtype=torch.float32) * 0.02
    xi_prior = torch.zeros(6, dtype=torch.float32)
    lam0 = torch.eye(6, dtype=torch.float32) * 10.0
    damping = 1e-2

    # Numerical equivalence check vs PyTorch
    Jw = J * w.unsqueeze(1)
    H_py = J.T @ Jw + lam0
    H_damped_py = H_py + damping * torch.diag(torch.diag(H_py).clamp(min=1e-6))
    g_py = -(J.T @ (w * r)) - lam0 @ (xi - xi_prior)
    dxi_py = torch.linalg.solve(H_damped_py, g_py)
    dT_py = batch_exp_se3(dxi_py.unsqueeze(0)).squeeze(0)

    dxi_cpp, dT_cpp, H_cpp = neuro_calib_cuda.se3_damped_gn_step(J, r, w, xi, xi_prior, lam0, damping)

    print(f"Max |delta_xi_cpp - delta_xi_py|: {torch.max(torch.abs(dxi_cpp - dxi_py)).item():.3e}")
    print(f"Max |dT_cpp       - dT_py|      : {torch.max(torch.abs(dT_cpp - dT_py)).item():.3e}")

    # Latency benchmark (8 Gauss-Newton iterations per frame, 500 frames)
    n_frames = 500
    n_iters = 8

    # Warmup
    for _ in range(20):
        neuro_calib_cuda.se3_damped_gn_step(J, r, w, xi, xi_prior, lam0, damping)

    t0 = time.perf_counter()
    for _ in range(n_frames * n_iters):
        neuro_calib_cuda.se3_damped_gn_step(J, r, w, xi, xi_prior, lam0, damping)
    t_cpp_ms = (time.perf_counter() - t0) * 1000.0 / n_frames

    t0 = time.perf_counter()
    for _ in range(n_frames * n_iters):
        Jw = J * w.unsqueeze(1)
        H_p = J.T @ Jw + lam0
        H_d = H_p + damping * torch.diag(torch.diag(H_p).clamp(min=1e-6))
        g_p = -(J.T @ (w * r)) - lam0 @ (xi - xi_prior)
        dx = torch.linalg.solve(H_d, g_p)
        _ = batch_exp_se3(dx.unsqueeze(0))
    t_py_ms = (time.perf_counter() - t0) * 1000.0 / n_frames

    print(f"Python SE(3) Solver (8 iters/frame): {t_py_ms:.3f} ms/frame ({1000.0 / t_py_ms:.1f} Hz)")
    print(f"C++    SE(3) Solver (8 iters/frame): {t_cpp_ms:.3f} ms/frame ({1000.0 / t_cpp_ms:.1f} Hz) -> {t_py_ms / t_cpp_ms:.2f}x speedup")

if __name__ == "__main__":
    main()
