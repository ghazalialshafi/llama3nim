# Nim LLaMA 3 SIMD Inference

A small and fast LLaMA 3 inference engine written in Nim using SIMD and multithreading.  
It runs GGUF models directly on CPU with native optimizations. It is fast but still 3-4x slower than llama.cpp as it don't have good loading and cache logic and lot of thread swapping.

---

## Clone

```bash
https://github.com/ghazalialshafi/llama3nim.git
cd llama3nim
```

---

## Install Dependencies

```bash
nimble install nimsimd malebolgia
```

---

## Download a Model

Example 3B Q4_0:

```bash
curl -L -O https://huggingface.co/mukel/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_0.gguf
```

Example 1B Q8_0:

```bash
curl -L -O https://huggingface.co/mukel/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf
```

Place the model file in the project directory.

---

## Build and Run

### Example 1B Q8  Model tested

```bash
nim c -d:danger -r \
  --passC:"-march=native -mfma -mavx2 -ffast-math" \
  --threads:on \
  llama3.nim \
  --model:Llama-3.2-1B-Instruct-Q8_0.gguf \
  --prompt:"why is sky blue?" \
  --max-tokens:128 \
  --seed:42
```

### Example 3B Q4 Model tested

```bash
nim c -d:danger -r \
  --passC:"-march=native -mfma -mavx2 -ffast-math" \
  --threads:on \
  llama3.nim \
  --model:Llama-3.2-3B-Instruct-Q4_0.gguf \
  --prompt:"why is sky blue?" \
  --max-tokens:128 \
  --seed:42
```

---

## Usage

```
Usage: llama3 [options]

Options:
  --model, -m <path>            required, path to .gguf file
  --interactive, --chat, -i     run in chat mode
  --instruct                    run in instruct (once) mode, default mode
  --prompt, -p <string>         input prompt
  --system-prompt, -sp <string> (optional) system prompt
  --temperature, -temp <float>  temperature in [0,inf], default 0.1
  --top-p <float>               p value in top-p (nucleus) sampling in [0,1] default 0.95
  --seed <long>                 random seed, default cpuTime()
  --max-tokens, -n <int>        number of steps to run for < 0 = limited by context length, default 512
  --stream <boolean>            print tokens during generation, default true
  --echo <boolean>              print ALL tokens to stderr, default false
```

---

## Notes

- CPU-only inference
- Optimized for SIMD and multithreading
- Works with quantized GGUF models
- Performance depends on your hardware also

This project aims to keep LLaMA 3 inference in Nim and keep it simple, fast and easy to modify.

There are few useless imports in the project and I had planned something but I didn't implemented that so sorry for warnings and also unfortunately I didn't got time to implement SIMD everywhere so some are still scalar, also there is lot thread swaping as I don't know about malebolgia