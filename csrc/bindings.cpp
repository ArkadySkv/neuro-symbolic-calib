#include <torch/extension.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

torch::Tensor project_lidar_cuda(
    torch::Tensor points,
    torch::Tensor T_cam_velo,
    torch::Tensor K,
    int img_h,
    int img_w,
    float min_depth
);


std::vector<torch::Tensor> se3_damped_gn_step(
    torch::Tensor J, torch::Tensor r, torch::Tensor w,
    torch::Tensor xi, torch::Tensor xi_prior, torch::Tensor lambda_prior, double damping);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "project_lidar_cuda",
        &project_lidar_cuda,
        "Fast Z-buffered LiDAR-to-Camera projection (CUDA)",
        py::arg("points"),
        py::arg("T_cam_velo"),
        py::arg("K"),
        py::arg("img_h"),
        py::arg("img_w"),
        py::arg("min_depth") = 0.5f
    );
    m.def("se3_damped_gn_step", &se3_damped_gn_step, "Damped SE(3) Gauss-Newton Cholesky Step (C++)");
}
