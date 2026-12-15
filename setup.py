import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

setup(
    name="neuro_calib_cuda",
    version="0.1.0",
    description="Custom CUDA kernels for neuro-symbolic LiDAR-Camera calibration",
    ext_modules=[
        CUDAExtension(
            name="neuro_calib_cuda",
            sources=[
                "csrc/bindings.cpp", "csrc/se3_optimizer.cpp",
                "csrc/lidar_proj_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--use_fast_math",
                    "-gencode=arch=compute_89,code=sm_89",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
