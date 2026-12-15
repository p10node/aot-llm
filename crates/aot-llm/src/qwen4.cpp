// Compiled after the GGUF-specific constants emitted by qwen4.rs.
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

using namespace std;
static int run(const vector<string> &args) {
    string prompt, system, device, path(reinterpret_cast<const char *>(model_path));
    int count = 128;
    bool info = false, raw = false, verbose = false;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto &arg = args[i];
        auto value = [&]() { return args.at(++i); };
        if (arg == "--prompt") prompt = value();
        else if (arg == "--system") system = value();
        else if (arg == "--device") device = value();
        else if (arg == "--weights") path = value();
        else if (arg == "-n" || arg == "--max-tokens") count = stoi(value());
        else if (arg == "--info") info = true;
        else if (arg == "--raw") raw = true;
        else if (arg == "--verbose") verbose = true;
        else if (arg == "--help") {
            cout << "Qwen4 " << budget << " GiB [--prompt TEXT] [--system TEXT] [-n N] [--raw] "
                 << "[--device CUDA0|cpu] [--weights FIRST_SHARD] [--info] [--verbose]\n";
            return 0;
        } else throw invalid_argument("unknown option: " + arg);
    }
    if (count < 1 || count >= 4096) throw invalid_argument("expected 1..4095 generated tokens");
    if (!verbose) llama_log_set([](ggml_log_level level, const char *msg, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) cerr << msg;
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[2] = {};
    size_t available = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (!device.empty() && device != ggml_backend_dev_name(d)) continue;
        size_t free, total;
        ggml_backend_dev_memory(d, &free, &total);
        if (free > available) {
            devices[0] = d;
            available = free;
        }
    }
    if (!devices[0] && !device.empty() && device != "cpu") throw invalid_argument("GPU unavailable: " + device);
    auto p = plans[0];
    for (auto candidate : plans) {
        if (candidate.bytes + reserve_bytes <= available) p = candidate;
    }
    cerr << "Qwen4 " << budget << " GiB | " << (devices[0] ? ggml_backend_dev_name(devices[0]) : "CPU")
         << " | GPU weights ~" << p.bytes / (1u << 20) << " MiB | expert layers on CPU " << p.cpu_experts
         << "/" << layers << " | mmap + lazy Engram | ctx 4096\n";
    if (info) {
        const auto &target = plans[size(plans) - 1];
        cerr << "Profile ceiling: " << target.bytes / (1u << 20) << " MiB of GPU weights, "
             << target.cpu_experts << " expert layers on CPU. Weights: " << path << endl;
        return 0;
    }
    if (prompt.empty()) getline(cin, prompt);
    if (prompt.empty()) throw invalid_argument("empty prompt");
    if (!raw) {
        string prefix = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
        if (!system.empty()) prefix += "<|im_start|>system\n" + system + "<|im_end|>\n";
        prompt = prefix + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    }
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.devices = devices;
    mp.n_gpu_layers = p.gpu_layers;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    string pattern;
    for (int i = 0; i < p.cpu_experts; ++i)
        pattern += (i ? "|" : "") + to_string(i);
    vector<llama_model_tensor_buft_override> overrides;
    if (!pattern.empty()) {
        pattern = "^blk\\.(" + pattern + ")\\.ffn_.*_exps\\.weight$";
        overrides.push_back({pattern.c_str(), ggml_backend_cpu_buffer_type()});
    }
    overrides.push_back({nullptr, nullptr});
    mp.tensor_buft_overrides = overrides.data();
    unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    if (!model) throw runtime_error("cannot load model: " + path);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 128;
    unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw runtime_error("context allocation failed");
    const auto vocab = llama_model_get_vocab(model.get());
    vector<llama_token> tokens(cp.n_ctx);
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
    if (n <= 0 || n + count > int(cp.n_ctx)) throw invalid_argument("prompt + generation exceeds context");
    unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    int pos = 0;
    for (int step = 0; step < count; ++step) {
        for (int start = 0; start < n; start += cp.n_batch) {
            llama_batch_ext_clear(batch.get());
            int len = min(n - start, int(cp.n_batch));
            for (int j = 0; j < len; ++j, ++pos) {
                int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[start+j]);
                if (idx < 0) throw runtime_error("invalid batch");
                llama_batch_ext_set_pos(batch.get(), idx, &pos);
            }
            llama_batch_ext_set_output_logits(batch.get(), len - 1, true);
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) throw runtime_error("decode failed");
        }
        auto id = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, id)) break;
        char piece[1024];
        int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
        if (len < 0) throw runtime_error("invalid token");
        cout.write(piece, len).flush();
        tokens[0] = id;
        n = 1;
    }
    cout << endl;
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) try {
    SetConsoleOutputCP(CP_UTF8);
    vector<string> args;
    for (int i = 0; i < argc; ++i) {
        int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
        string s(n, 0);
        WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, s.data(), n, nullptr, nullptr);
        s.pop_back();
        args.push_back(s);
    }
#else
int main(int argc, char **argv) try {
    vector<string> args(argv, argv + argc);
#endif
    int rc = run(args);
    llama_backend_free();
    return rc;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
