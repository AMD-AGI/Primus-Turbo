# Acknowledgements

Primus-Turbo builds on open-source work from the wider community. We especially thank:

- [**FlyDSL**](https://github.com/ROCm/FlyDSL): a Python DSL and MLIR compiler stack for AMD GPU kernels. Many of our GEMM and grouped GEMM kernels are written with it; those files carry FlyDSL attribution and remain under Apache-2.0 (see `LICENSE` and `LICENSE-APACHE`).
- [**AITER**](https://github.com/ROCm/aiter): AI Tensor Engine for ROCm; an optional backend of the MXFP4 and MXFP6 GEMM.
- [**tritonBLAS**](https://github.com/ROCm/tritonBLAS): Triton GEMM kernels for AMD GPUs. Our persistent BF16 / FP16 and FP8 GEMM kernels are adapted from it.
- [**Triton**](https://github.com/ROCm/triton): the compiler of our Triton kernels.
- [**composable_kernel**](https://github.com/ROCm/composable_kernel), **hipBLASLt** and [**HipKittens**](https://github.com/HazyResearch/HipKittens): libraries behind the CK, HIPBLASLT and HipKittens kernels.
