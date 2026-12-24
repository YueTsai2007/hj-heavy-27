#pragma once
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>

namespace v5 {

// Configure ONNX Runtime SessionOptions for CPU and optional Linux CUDA/TensorRT EPs.
// Gracefully falls back to CPU if the requested GPU provider is unavailable in the linked ORT build.
inline std::string configure_ort_options(
    Ort::SessionOptions& options,
    int threads = 1,
    const std::string& ep_raw = "cpu"
) {
    const int n_threads = std::max(1, threads);
    options.SetIntraOpNumThreads(n_threads);
    options.SetInterOpNumThreads(1);
    if (n_threads > 1) options.AddConfigEntry("session.force_spinning_stop", "1");
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    std::string ep = ep_raw;
    std::transform(ep.begin(), ep.end(), ep.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ep.empty() || ep == "cpu") return "cpu";

    auto providers = Ort::GetAvailableProviders();
    auto has_provider = [&](const std::string& name) {
        return std::find(providers.begin(), providers.end(), name) != providers.end();
    };

    if (ep == "tensorrt") {
        if (has_provider("TensorrtExecutionProvider")) {
            try {
                OrtTensorRTProviderOptions trt{};
                trt.device_id = 0;
                trt.trt_fp16_enable = 1;
                trt.trt_engine_cache_enable = 1;
                options.AppendExecutionProvider_TensorRT(trt);
                if (has_provider("CUDAExecutionProvider")) {
                    OrtCUDAProviderOptions cuda{};
                    cuda.device_id = 0;
                    options.AppendExecutionProvider_CUDA(cuda);
                }
                return "tensorrt";
            } catch (const Ort::Exception& e) {
                std::cerr << "[ORT] TensorRT EP failed (" << e.what() << "), falling back.\n";
            }
        } else {
            std::cerr << "[ORT] TensorrtExecutionProvider not available in this ORT build; falling back.\n";
        }
        ep = "cuda";
    }

    if (ep == "cuda") {
        if (has_provider("CUDAExecutionProvider")) {
            try {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = 0;
                options.AppendExecutionProvider_CUDA(cuda);
                return "cuda";
            } catch (const Ort::Exception& e) {
                std::cerr << "[ORT] CUDA EP failed (" << e.what() << "), falling back to CPU.\n";
            }
        } else {
            std::cerr << "[ORT] CUDAExecutionProvider not available in this ORT build; falling back to CPU.\n";
        }
    }
    return "cpu";
}

}  // namespace v5
