// ONNX Runtime lifecycle and provider selection, independent of MATLAB arrays.
#pragma once
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <windows.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Own the private ONNX libraries and at most one cached session per device.
class Runtime {
    std::vector<HMODULE> libraries_;
    std::unique_ptr<Ort::Env> environment_;
    std::unique_ptr<Ort::Session> cpu_, gpu_;
    std::string cpuPath_, gpuPath_, fallback_;
    std::filesystem::path directory_;
    bool cudaLoaded_ = false;
    bool profiling_ = false;

    // Load one required DLL from the private runtime directory.
    void load(const std::wstring& name) {
        const auto path = directory_ / name;
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("Required private runtime library is missing: " + path.string());
        HMODULE library = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!library)
            throw std::runtime_error("Cannot load " + path.string() +
                " (Windows error " + std::to_string(GetLastError()) + ").");
        libraries_.push_back(library);
    }

    // Preload CUDA dependencies once before constructing a GPU session.
    void loadCuda() {
        if (cudaLoaded_) return;
        // Explicit absolute-path preloads avoid a global PATH/DLL-search change.
        for (const auto* name : {L"nvJitLink_130_0.dll", L"cudart64_13.dll",
            L"cublasLt64_13.dll", L"cublas64_13.dll", L"cufft64_12.dll",
            L"cudnn64_9.dll", L"cudnn_ops64_9.dll", L"cudnn_graph64_9.dll",
            L"cudnn_engines_precompiled64_9.dll", L"cudnn_heuristic64_9.dll",
            L"cudnn_engines_runtime_compiled64_9.dll", L"cudnn_adv64_9.dll",
            L"cudnn_cnn64_9.dll", L"cudnn_engines_tensor_ir64_9.dll",
            L"cudnn_ext64_9.dll"}) load(name);
        cudaLoaded_ = true;
    }

    // Construct a session for one model and validate the exported head interface.
    std::unique_ptr<Ort::Session> create(const std::string& path, bool gpu, bool profile = false) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (gpu) {
            loadCuda();
            OrtCUDAProviderOptionsV2* cuda = nullptr;
            const auto& api = Ort::GetApi();
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&cuda));
            std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)>
                guard(cuda, api.ReleaseCUDAProviderOptions);
            const char* keys[] = {"device_id", "use_tf32", "cudnn_conv_algo_search"};
            const char* values[] = {"0", "0", "HEURISTIC"};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda, keys, values, 3));
            options.AppendExecutionProvider_CUDA_V2(*cuda);
            // A real-node execution profile can be retrieved for GPU verification.
            if (profile) options.EnableProfiling((directory_ / L"epicl-cuda-profile").c_str());
        }
        auto result = std::make_unique<Ort::Session>(*environment_,
            std::filesystem::u8path(path).c_str(),options);
        if ((result->GetInputCount()!=3 && result->GetInputCount()!=4) ||
            (result->GetOutputCount()!=1 && result->GetOutputCount()!=2))
            throw std::runtime_error("Model must expose three or four EpICL inputs and one or two outputs.");
        return result;
    }

public:
    std::string active = "none";
    bool newFallback = false;

    // Initialize the C++ wrapper from the private DLL rather than MATLAB's runtime.
    explicit Runtime(const std::filesystem::path& directory) : directory_(directory) {
        try {
        load(L"epicl_onnxruntime.dll");
        using GetApiBase = const OrtApiBase* (ORT_API_CALL*)();
        auto getApi = reinterpret_cast<GetApiBase>(
            GetProcAddress(libraries_.front(),"OrtGetApiBase"));
        if (!getApi) throw std::runtime_error("Runtime does not export OrtGetApiBase.");
        const OrtApi* api = getApi()->GetApi(ORT_API_VERSION);
        if (!api) throw std::runtime_error("ONNX Runtime SDK/DLL API versions do not match.");
        Ort::InitApi(api);
        environment_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING,"tabularopt");
        } catch (...) {
            for (auto it=libraries_.rbegin(); it!=libraries_.rend(); ++it) FreeLibrary(*it);
            throw;
        }
    }

    // Destroy ONNX objects before unloading their libraries, in reverse load order.
    ~Runtime() {
        gpu_.reset(); cpu_.reset(); environment_.reset();
        for (auto it=libraries_.rbegin(); it!=libraries_.rend(); ++it) FreeLibrary(*it);
    }

    // Expose the initialization failure reported when auto mode falls back.
    const std::string& fallbackReason() const { return fallback_; }

    // Reuse a matching session; auto mode remembers CUDA initialization failure.
    Ort::Session& session(const std::string& path,const std::string& requested,bool profile) {
        newFallback = false;
        if (requested!="cpu" && (requested=="gpu" || fallback_.empty())) {
            try {
                if (!gpu_ || gpuPath_!=path || profiling_!=profile) {
                    gpu_ = create(path,true,profile);
                    gpuPath_ = path;
                    profiling_ = profile;
                }
                fallback_.clear();
                active = "gpu";
                return *gpu_;
            } catch (const std::exception& error) {
                if (requested=="gpu") throw;
                // Only automatic CUDA initialization has a CPU recovery path.
                // Model/input failures also occur in the CPU creation below.
                fallback_ = error.what();
                newFallback = true;
            }
        }
        if (!cpu_ || cpuPath_!=path) {
            cpu_ = create(path,false);
            cpuPath_ = path;
        }
        active = "cpu";
        return *cpu_;
    }

    // Finish profiling and release the GPU session before returning the trace path.
    std::string finishProfile() {
        if (!gpu_ || !profiling_)
            throw std::runtime_error("Run GPU inference with profiling=true before requesting its profile.");
        Ort::AllocatorWithDefaultOptions allocator;
        auto filename = gpu_->EndProfilingAllocated(allocator);
        const std::string path(filename.get());
        gpu_.reset(); gpuPath_.clear();
        return path;
    }
};
