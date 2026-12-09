# Relearning transformers: curriculum (draft v1, 2026-12-07)

Context: studying on modest, older hardware, with ML knowledge current to around 2020.

## Goals, in priority order
1. Low-level GPU programming: understand how matmul and attention run on a GPU
2. Working fluency with the current open-source ML libraries
3. Reason about, and train, a small model end to end

## How each module works
Watch or read, predict, write the code yourself, pass the check, then explain it back.
Each module starts with a short recall quiz on earlier ones. There are no dates.
Hour figures are rough guesses for part-time study; we adjust them as we go.

## Hardware plan
| Work | Where |
|---|---|
| Phases 1-3 and most of 5, 7 | local CPU, small models |
| GPU kernels (phase 4) | local GPU through Vulkan |
| Larger training runs (phases 6, 8) | free Colab/Kaggle GPU (optional rented GPU) |

The Vulkan work does not by itself make PyTorch run on the local GPU.
An older, small-memory GPU is enough for learning kernels, though it may lack newer features.

## Libraries: what you will meet, and when
PyTorch is still the standard for research and open-source LLM work.

| Library | Purpose | Phase |
|---|---|---|
| NumPy, PyTorch | tensors, autograd, training | 1-3 |
| einops | readable tensor reshaping | 3 |
| tiktoken, Hugging Face `tokenizers` | tokenization | 3 |
| wgpu-py (WGSL shaders) | GPU compute | 4 |
| `transformers`, `datasets`, `safetensors` | models, data, weights | 5-6 |
| Weights & Biases or TensorBoard | experiment tracking | 6 |
| llama.cpp, vLLM (reading) | inference | 7 |
| `peft`, `trl` | fine-tuning, RL | 8 |

## Phase 0: setup (2-3 h)
- pdm project, CPU build of PyTorch, pytest, git
- GPU smoke test: list adapters and run a trivial compute shader
- **Check:** the physical GPU (not a software fallback) appears and the shader returns correct output.

## Phase 1: backprop from nothing (12-18 h)
- Watch: Zero to Hero 1, micrograd
- Build: scalar autograd engine, then a tiny MLP, from a blank file
- Then: type out and annotate microgpt (Karpathy's blog), a whole GPT in plain Python.
  Treat it as a preview; phase 3 fills it in.
- **Check:** gradients match finite differences; derive softmax + cross-entropy gradient on paper.

## Phase 2: tensors and training mechanics (25-35 h)
- Watch: Zero to Hero 2-6 (makemore: bigram, MLP, activations/BatchNorm, manual backprop, WaveNet)
- Build: each model in PyTorch; manual tensor backprop is not optional
- Read: Adam, then AdamW
- **Check:** your manual gradients match autograd; diagnose a deliberately broken network from its statistics.

## Phase 3: GPT from scratch (20-30 h)
- Watch: "Let's build GPT"; "Let's build the GPT Tokenizer"
- Read: Attention Is All You Need (reread)
- Build, in order: a small decoder-only transformer, then its tokenizer
  1. bigram baseline
  2. one attention head
  3. multiple heads
  4. a block: add the MLP, residuals and layer norm
  5. stack blocks and train a character GPT
  6. BPE tokenizer (compare with minbpe)
- **Check:** write causal multi-head attention from memory; estimate parameters, FLOPs and memory for a given config.

## Phase 3b: BERT, the encoder side (4-8 h)
- Read: BERT (reread); ModernBERT
- Build: remove the causal mask from your GPT and train with masked-token prediction;
  use the result for a small classification or similarity task
- **Check:** explain why it cannot generate text the way your GPT does, and when an encoder
  is a better choice than an LLM call (embeddings, reranking, classification).

## Phase 4: GPU programming (30-40 h)
Host code in Python (wgpu-py), kernels in WGSL. WebGPU is a layer above Vulkan: it removes
most of the boilerplate and needs no C++, while the kernel concepts carry over to CUDA.
- Concepts: invocations, workgroups, buffers, shared memory, barriers, occupancy,
  memory coalescing, arithmetic intensity and the roofline model
- Build: vector add, reduction, naive matmul, tiled matmul, softmax, attention
- Optional: naive and tiled matmul in C on the CPU, as a gentle first look at C
- Optional: rewrite one kernel in raw Vulkan/GLSL to see what WebGPU hid
- Read: Vulkan docs "Vulkan Compute for ML"; FlashAttention
- **Capstone:** run your phase 3 GPT's forward pass on the local GPU.
- **Check:** outputs match PyTorch within tolerance; benchmark each step and explain the speedups.

## Phase 5: what changed in architecture since 2020 (20-30 h)
- Add one at a time to your GPT, measuring each: pre-norm, RMSNorm, SwiGLU, RoPE,
  KV cache, grouped-query attention, mixture-of-experts
- Read: one paper per feature; then a recent open model's technical report
- **Check:** read an open model's config and code and account for every field that matters.

## Phase 6: train a small model end to end (30-40 h)
- Topics: data cleaning, mixed precision, gradient accumulation, LR schedules, checkpoints,
  evaluation, scaling laws; distributed training (concepts)
- Watch: "Let's reproduce GPT-2"
- Read: Chinchilla; selected Stanford CS336 lectures and assignments; nanochat source
- Build: pretrain a small model on a free or rented GPU
- **Check:** predict loss curve, run time and memory before the run, then compare.

## Phase 7: inference and efficiency (15-25 h)
- Quantization, sampling, speculative decoding, batching
- Build: int8 or int4 matmul kernel on the local GPU; speculative decoding on your model
- Read: llama.cpp and vLLM design material
- **Check:** explain, with measurements, whether a workload is compute- or bandwidth-bound.
- Practical tie-in: why API latency, prompt caching and token pricing behave as they do.

## Phase 8: post-training and RL (30-40 h)
- RL refresher: policy gradient, PPO
- LoRA, supervised fine-tuning, RLHF, DPO, GRPO, reasoning models
- Build: fine-tune your model or a small open one; a toy GRPO task with a checkable reward
- Read: InstructGPT, DPO, DeepSeekMath (GRPO), DeepSeek-R1
- **Check:** implement the DPO and GRPO losses yourself before using `trl`.

## Phase 9: electives
Agents and tool use, multimodal, diffusion, interpretability, compilers (`torch.compile`, Triton).
Check what is current when you get here.

- Optional: complex-valued gradients (Wirtinger calculus). Learn a complex frequency-domain
  filter with `torch.fft`; read the complex numbers section of the PyTorch autograd notes.
  Best tried any time after phase 2.

## Core links
- Zero to Hero: https://karpathy.ai/zero-to-hero.html
- micrograd, minbpe, nanochat: https://github.com/karpathy
- CS336: https://cs336.stanford.edu
- wgpu-py: https://github.com/pygfx/wgpu-py
- Vulkan Compute for ML: https://docs.vulkan.org/tutorial/latest/ML_Inference/Vulkan_Compute_for_ML/04_matrix_operations.html

## Progress
- [ ] 0 Setup
- [ ] 1 Backprop
- [ ] 2 Training mechanics
- [ ] 3 GPT
- [ ] 3b BERT
- [ ] 4 GPU programming
- [ ] 5 Modern architecture
- [ ] 6 End-to-end training
- [ ] 7 Inference
- [ ] 8 Post-training and RL
- [ ] 9 Electives
