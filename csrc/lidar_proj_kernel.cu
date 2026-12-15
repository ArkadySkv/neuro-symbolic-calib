#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Transform 3D points -> camera frame, project to (u, v),
// and resolve occlusions atomically via 32-bit integer depth Z-buffer.
__global__ void zbuffer_depth_kernel(
    const float* __restrict__ points,      // (N, 4): [x, y, z, intensity]
    const float* __restrict__ T_cam_velo,  // (4, 4): row-major extrinsic matrix
    const float* __restrict__ K,           // (3, 3): row-major intrinsic matrix
    int32_t* __restrict__ zbuffer_int,     // (H, W): initialized to INT32_MAX
    int* __restrict__ point_uv_idx,        // (N, 2): stores [u, v] or [-1, -1]
    float* __restrict__ point_depths,      // (N,): stores valid depth z
    int num_points,
    int img_h,
    int img_w,
    float min_depth
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = points[idx * 4 + 0];
    float y = points[idx * 4 + 1];
    float z = points[idx * 4 + 2];

    // Rigid transformation: P_cam = R * P_velo + t
    float xc = T_cam_velo[0] * x + T_cam_velo[1] * y + T_cam_velo[2] * z + T_cam_velo[3];
    float yc = T_cam_velo[4] * x + T_cam_velo[5] * y + T_cam_velo[6] * z + T_cam_velo[7];
    float zc = T_cam_velo[8] * x + T_cam_velo[9] * y + T_cam_velo[10] * z + T_cam_velo[11];

    if (zc <= min_depth) {
        point_uv_idx[idx * 2 + 0] = -1;
        point_uv_idx[idx * 2 + 1] = -1;
        return;
    }

    // Perspective projection using intrinsics K
    float inv_z = 1.0f / zc;
    float u_f = (K[0] * xc + K[1] * yc + K[2] * zc) * inv_z;
    float v_f = (K[3] * xc + K[4] * yc + K[5] * zc) * inv_z;

    int u = __float2int_rn(u_f);
    int v = __float2int_rn(v_f);

    if (u < 0 || u >= img_w || v < 0 || v >= img_h) {
        point_uv_idx[idx * 2 + 0] = -1;
        point_uv_idx[idx * 2 + 1] = -1;
        return;
    }

    point_uv_idx[idx * 2 + 0] = u;
    point_uv_idx[idx * 2 + 1] = v;
    point_depths[idx] = zc;

    // Convert positive float depth to monotonic sortable int32 (0.1mm precision)
    int32_t z_fixed = static_cast<int32_t>(zc * 10000.0f);
    atomicMin(&zbuffer_int[v * img_w + u], z_fixed);
}

// Write winning (closest) depth and reflectance intensity into output (2, H, W) tensor
__global__ void write_output_kernel(
    const float* __restrict__ points,
    const int32_t* __restrict__ zbuffer_int,
    const int* __restrict__ point_uv_idx,
    const float* __restrict__ point_depths,
    float* __restrict__ out_map, // (2, H, W)
    int num_points,
    int img_h,
    int img_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    int u = point_uv_idx[idx * 2 + 0];
    if (u < 0) return;

    int v = point_uv_idx[idx * 2 + 1];
    float zc = point_depths[idx];
    int32_t z_fixed = static_cast<int32_t>(zc * 10000.0f);

    int pixel_offset = v * img_w + u;
    if (zbuffer_int[pixel_offset] == z_fixed) {
        int plane_size = img_h * img_w;
        out_map[0 * plane_size + pixel_offset] = zc;
        out_map[1 * plane_size + pixel_offset] = points[idx * 4 + 3];
    }
}

}

torch::Tensor project_lidar_cuda(
    torch::Tensor points,
    torch::Tensor T_cam_velo,
    torch::Tensor K,
    int img_h,
    int img_w,
    float min_depth = 0.5f
) {
    TORCH_CHECK(points.is_cuda(), "points must be a CUDA tensor");
    TORCH_CHECK(T_cam_velo.is_cuda(), "T_cam_velo must be a CUDA tensor");
    TORCH_CHECK(K.is_cuda(), "K must be a CUDA tensor");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 4, "points must have shape (N, 4)");

    points = points.contiguous();
    T_cam_velo = T_cam_velo.contiguous();
    K = K.contiguous();

    int num_points = static_cast<int>(points.size(0));
    auto opts_float = points.options();
    auto opts_int = points.options().dtype(torch::kInt32);

    // Initialize Z-buffer to INT32_MAX (2147483647)
    torch::Tensor zbuffer_int = torch::full({img_h, img_w}, 2147483647, opts_int);
    torch::Tensor point_uv_idx = torch::empty({num_points, 2}, opts_int);
    torch::Tensor point_depths = torch::zeros({num_points}, opts_float);
    torch::Tensor out_map = torch::zeros({2, img_h, img_w}, opts_float);

    const int threads = 256;
    const int blocks = (num_points + threads - 1) / threads;

    zbuffer_depth_kernel<<<blocks, threads>>>(
        points.data_ptr<float>(),
        T_cam_velo.data_ptr<float>(),
        K.data_ptr<float>(),
        zbuffer_int.data_ptr<int32_t>(),
        point_uv_idx.data_ptr<int>(),
        point_depths.data_ptr<float>(),
        num_points,
        img_h,
        img_w,
        min_depth
    );

    write_output_kernel<<<blocks, threads>>>(
        points.data_ptr<float>(),
        zbuffer_int.data_ptr<int32_t>(),
        point_uv_idx.data_ptr<int>(),
        point_depths.data_ptr<float>(),
        out_map.data_ptr<float>(),
        num_points,
        img_h,
        img_w
    );

    return out_map;
}

