// MATLAB tensor boundary. Runtime.hpp owns sessions and CPU/CUDA selection.
#include "mex.h"
#include "Runtime.hpp"
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::unique_ptr<Runtime> runtime;

struct InputError : std::runtime_error { using std::runtime_error::runtime_error; };

// Release runtime resources when MATLAB clears the MEX module.
void cleanup() {
    runtime.reset();
}

// Convert a MATLAB character row to UTF-8 while releasing MATLAB's buffer.
std::string text(const mxArray* value) {
    if (!mxIsChar(value) || mxGetM(value)!=1)
        throw InputError("Expected a character row vector.");
    char* decoded = mxArrayToUTF8String(value);
    if (!decoded) throw InputError("Cannot decode text input.");
    std::string result(decoded);
    mxFree(decoded);
    return result;
}

// Validate tensor storage before accessing MATLAB data pointers.
void validate(const mxArray* value) {
    if (!mxIsSingle(value) || mxIsComplex(value) || mxIsSparse(value) ||
        mxGetNumberOfDimensions(value) != 2)
        throw InputError("Inputs must be full, real, two-dimensional single arrays.");
    const auto* data = static_cast<const float*>(mxGetData(value));
    for (size_t i = 0; i < mxGetNumberOfElements(value); ++i)
        if (!std::isfinite(data[i])) throw InputError("Inputs must be finite.");
}

// Copy a MATLAB matrix into the row-major layout expected by ONNX.
std::vector<float> rowMajor(const mxArray* value) {
    const size_t rows = mxGetM(value), cols = mxGetN(value);
    const auto* source = static_cast<const float*>(mxGetData(value));
    std::vector<float> result(rows * cols);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            result[r * cols + c] = source[r + rows * c];
    return result;
}
}

// [HEAD, DEVICE] = epicl_mex(MODEL, XC, YC, XQ, MODE, PROFILE, LATENT_DRAW).
// PROFILE = epicl_mex('profile') ends CUDA profiling and releases that session.
void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    try {
        if (nrhs==1 && nlhs==1 && text(prhs[0])=="profile") {
            if (!runtime) throw InputError("No inference session exists.");
            plhs[0] = mxCreateString(runtime->finishProfile().c_str());
            return;
        }
        if (nrhs<4 || nrhs>7 || (nlhs<1 || nlhs>3))
            throw InputError("Expected four to seven inputs and one to three outputs.");
        const std::string path = text(prhs[0]);
        const std::string requested = nrhs>=5 ? text(prhs[4]) : "cpu";
        if (nrhs>=6 && (!mxIsLogicalScalar(prhs[5])))
            throw InputError("Profiling flag must be a logical scalar.");
        const bool profile = nrhs>=6 && mxIsLogicalScalarTrue(prhs[5]);
        if (requested!="cpu" && requested!="gpu" && requested!="auto")
            throw InputError("Execution mode must be cpu, gpu or auto.");
        for (int i = 1; i < 4; ++i) validate(prhs[i]);
        const int64_t n = static_cast<int64_t>(mxGetM(prhs[1]));
        const int64_t f = static_cast<int64_t>(mxGetN(prhs[1]));
        const int64_t q = static_cast<int64_t>(mxGetM(prhs[3]));
        if (n < 2 || f < 1 || q < 1 || mxGetM(prhs[2]) != n ||
            mxGetN(prhs[2]) != 1 || mxGetN(prhs[3]) != f)
            throw InputError("Require XC[n,f], YC[n,1], XQ[q,f], n>=2, q>=1, f>=1.");
        if (!runtime) {
            // MATLAB ships another onnxruntime.dll. Load our distinctly named
            // runtime beside this MEX, not from PATH or MATLAB's bin directory.
            HMODULE self = nullptr;
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&cleanup), &self);
            std::vector<wchar_t> filename(32768);
            if (!GetModuleFileNameW(self, filename.data(), static_cast<DWORD>(filename.size())))
                throw std::runtime_error("Cannot locate the MEX module.");
            auto directory = std::filesystem::path(filename.data()).parent_path() / L"runtime";
            runtime = std::make_unique<Runtime>(directory);
            mexAtExit(cleanup);
        }
        auto& session = runtime->session(path,requested,profile);
        if (session.GetInputCount() != static_cast<size_t>(nrhs==7 ? 4 : 3))
            throw InputError("The latent draw must be supplied exactly when the model requires it.");
        if (runtime->newFallback)
            mexWarnMsgIdAndTxt("tabularopt:GPUFallback","CUDA initialization failed; using CPU: %s",
                runtime->fallbackReason().c_str());
        auto xc = rowMajor(prhs[1]), yc = rowMajor(prhs[2]), xq = rowMajor(prhs[3]);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 2> sc{n, f}, sq{q, f};
        std::array<int64_t, 1> sy{n};
        std::array<Ort::Value, 3> inputs{
            Ort::Value::CreateTensor<float>(memory, xc.data(), xc.size(), sc.data(), 2),
            Ort::Value::CreateTensor<float>(memory, yc.data(), yc.size(), sy.data(), 1),
            Ort::Value::CreateTensor<float>(memory, xq.data(), xq.size(), sq.data(), 2)
        };
        const char* names[] = {"x_context", "y_context", "x_query", "latent_draw"};
        const char* outputs[] = {"head","kumo_quantiles"};
        // Tensor values reference these vectors, so their storage must outlive Run.
        std::vector<Ort::Value> allInputs;
        for (auto& input : inputs) allInputs.push_back(std::move(input));
        std::vector<float> latent;
        if (nrhs==7) {
            validate(prhs[6]);
            if (mxGetN(prhs[6])!=1 || mxGetM(prhs[6])<1)
                throw InputError("Latent draw must be a nonempty single column.");
            latent = rowMajor(prhs[6]);
            std::array<int64_t,1> sz{static_cast<int64_t>(latent.size())};
            allInputs.push_back(Ort::Value::CreateTensor<float>(memory, latent.data(), latent.size(), sz.data(), 1));
        }
        const size_t outputCount = session.GetOutputCount();
        const size_t requestedOutputs = nlhs>=3 ? outputCount : 1;
        auto result = session.Run(Ort::RunOptions{nullptr}, names, allInputs.data(), allInputs.size(),
            outputs, requestedOutputs);
        auto info = result[0].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 2 || shape[0] != n + q || shape[1] < 1)
            throw InputError("Invalid EpICL head output shape or type.");
        const auto* data = result[0].GetTensorData<float>();
        for (size_t i = 0; i < info.GetElementCount(); ++i)
            if (!std::isfinite(data[i])) throw InputError("ONNX returned nonfinite head channels.");
        plhs[0] = mxCreateNumericMatrix(static_cast<mwSize>(shape[0]),
            static_cast<mwSize>(shape[1]), mxSINGLE_CLASS, mxREAL);
        // Convert the row-major ONNX head back to MATLAB column-major storage.
        auto* destination = static_cast<float*>(mxGetData(plhs[0]));
        for (int64_t r = 0; r < shape[0]; ++r)
            for (int64_t c = 0; c < shape[1]; ++c)
                destination[r + shape[0] * c] = data[r * shape[1] + c];
        if (nlhs>=2) plhs[1] = mxCreateString(runtime->active.c_str());
        if (nlhs==3) {
            if (outputCount==1) {
                plhs[2] = mxCreateDoubleMatrix(0,0,mxREAL);
            } else {
                auto quantileInfo = result[1].GetTensorTypeAndShapeInfo();
                auto quantileShape = quantileInfo.GetShape();
                if (quantileInfo.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                    quantileShape.size()!=2 || quantileShape[0]!=q || quantileShape[1]!=999)
                    throw InputError("Invalid Kumo quantile output shape or type.");
                const auto* quantileData = result[1].GetTensorData<float>();
                for (size_t i = 0; i < quantileInfo.GetElementCount(); ++i)
                    if (!std::isfinite(quantileData[i]))
                        throw InputError("ONNX returned nonfinite Kumo quantiles.");
                plhs[2] = mxCreateNumericMatrix(static_cast<mwSize>(quantileShape[0]),
                    static_cast<mwSize>(quantileShape[1]), mxSINGLE_CLASS, mxREAL);
                auto* quantileDestination = static_cast<float*>(mxGetData(plhs[2]));
                for (int64_t r = 0; r < q; ++r)
                    for (int64_t c = 0; c < 999; ++c)
                        quantileDestination[r + q * c] = quantileData[r * 999 + c];
            }
        }
    } catch (const InputError& error) {
        mexErrMsgIdAndTxt("tabularopt:MexInput", "%s", error.what());
    } catch (const std::exception& error) {
        mexErrMsgIdAndTxt("tabularopt:OnnxRuntime", "%s", error.what());
    }
}
