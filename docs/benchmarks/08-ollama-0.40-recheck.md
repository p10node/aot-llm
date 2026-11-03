# 08: re-check against Ollama 0.40.13 (2026-11-03), Qwen3-0.6B Q4_K_M

Measured by Claude Code (Claude Fable 5.1) at the author's request, on the baseline machine (Apple M1 Pro, 16 GiB). Not a `bench.py` run; the numbers are from the binary's own statistics line and from Ollama's streaming API (`/api/chat`, `/api/generate`, `temperature 0`, `num_thread 8`, `num_gpu 0` or `99`). The same `Qwen3-0.6B-Q4_K_M.gguf` (unsloth) was compiled with `--gpu metal` and imported into Ollama with a one-line Modelfile.

The purpose was to check two rows of the README comparison table that turned out not to compare like with like:

* "process start" set aot-llm's warm start against Ollama's cold model load;
* "chat first token" set aot-llm's first token against Ollama's time for a whole 64-token request.

## Load

The machine was not idle: load average 9–10 during the decode runs (browser, VM, an unrelated Go build), 4.7–6.2 during the chat first-token runs. Decode numbers below are best-of-N with the spread given; first-token numbers are the more reliable set.

## Raw prompt, 10 tokens, 64 generated, greedy

| metric                  | aot-llm                                                                     | Ollama 0.40.13                                                   |
|-------------------------|-----------------------------------------------------------------------------|------------------------------------------------------------------|
| per-call overhead, warm | 1.7 ms process start (CPU), 27–69 ms (GPU)                                  | ~3 ms per request (total − prompt eval − decode), model resident |
| cold start              | not measured cleanly (first exec of a fresh binary includes the macOS scan) | 3.3 s model load (CPU), 1.05 s (GPU)                             |
| decode, CPU, 8 threads  | 107 tok/s best, 38 in a noisy run                                           | 59 tok/s best, 23–31 in noisy runs                               |
| decode, Metal           | 103–104 tok/s                                                               | 136–145 tok/s                                                    |
| prompt eval, Metal      | 142–221 tok/s                                                               | ~1000 tok/s                                                      |
| peak RSS                | 385–396 MB                                                                  | not measured                                                     |
| greedy text, CPU        | == llama.cpp Metal                                                          | CPU and Metal backends differ from each other                    |

## Chat first token, system prompt of `scripts/chat_system.txt` (227 chars), user turn "Why is the sky blue?", 72 prompt tokens, 16 generated

| case                                                  | first token     | notes                                                                         |
|-------------------------------------------------------|-----------------|-------------------------------------------------------------------------------|
| aot-llm, `--system` baked, CPU, warm (3 runs)         | 67 / 49 / 44 ms | 54 of 72 tokens cached; startup 1.2 ms                                        |
| aot-llm, `--system` baked, Metal, warm (3 runs)       | 89 / 88 / 42 ms | includes 24–30 ms Metal start-up                                              |
| aot-llm, plain binary, `--system` evaluated, CPU (2)  | 142 / 167 ms    | the baked prefix saves ~100 ms                                                |
| Ollama, CPU, cold (first request after `ollama stop`) | 2762 ms         | load 2594 ms, prompt eval 141 ms                                              |
| Ollama, CPU, warm (3 requests)                        | 53 / 51 / 41 ms | prompt_eval reports 72 tok in 18–27 ms: the server reuses the prefix KV cache |
| Ollama, Metal, cold                                   | 1165 ms         | load 801 ms, prompt eval 344 ms                                               |
| Ollama, Metal, warm (3 requests)                      | 49 / 47 / 53 ms |                                                                               |

The first run of each freshly built aot-llm binary showed a 280 ms "tokenize" phase (page-in / first-exec scan); later runs 0.7–1.2 ms.

## Reading

* With the model resident and the system prompt already in its KV cache, Ollama answers a chat turn in 41–53 ms; aot-llm with the baked prefix in 42–67 ms. That is a tie. The baked prefix buys about 100 ms over evaluating the system prompt, which is exactly what the server's cache buys Ollama.
* The difference is in the cold case (aot-llm pages weights in, Ollama loads a model: 0.6–0.7 s against 1.2–2.8 s) and in not needing a resident server at all.
* CPU decode is inconclusive at this load; GPU decode is ~30 % behind llama.cpp's Metal path, consistent with `07-metal.md`.
* Greedy CPU output matched llama.cpp's Metal output and not its CPU output on this prompt (llama.cpp's own backends disagree on it); the README's "token for token" claim is scoped to Ollama 0.34.4 accordingly.
