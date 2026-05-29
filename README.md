<img width="1298" height="451" alt="image" src="https://github.com/user-attachments/assets/d2f374b3-ead9-4a77-9295-dabdb5eede18" /># Attention Mechanisms Benchmark

> Implementing and benchmarking Multi-Head Attention, Grouped Query Attention, and Sigmoid Attention from scratch in PyTorch — measuring speed and memory usage across sequence lengths up to 2048 tokens, on Personal Computer, to compare it with Industry Standards which are ran on A100 Graphics card.

---

## What It Does

Builds three attention mechanisms used in real LLMs completely from scratch (no HuggingFace, no shortcuts) and runs them through a rigorous benchmark — measuring **inference time in milliseconds** and **GPU memory in MB** at sequence lengths of 128, 256, 512, 1024, and 2048 tokens. Results are printed as tables and plotted as graphs.

| Mechanism | Where It's Used | What Makes It Different |
|---|---|---|
| **Multi-Head Attention (MHA)** | Original Transformer (Vaswani et al., 2017) | Full Q, K, V projections for every head — the baseline |
| **Grouped Query Attention (GQA)** | LLaMA 2, Mistral, Gemma | Only 2 K/V heads shared across all 8 Q heads — saves memory |
| **Sigmoid Attention** | Research variant | Replaces softmax with sigmoid + a `−log(T)` bias to avoid saturation |

---

## How It Works

### Benchmark Design

- Input: random tensors of shape `(1, seq_len, 512)` — no real dataset needed
- **5 warmup runs** before timing starts (lets the GPU reach steady state)
- **20 timed runs** averaged per sequence length
- GPU memory tracked via `torch.cuda.max_memory_allocated()` after each run
- CUDA cache reset between runs so memory stats are clean and fair
- OOM errors caught gracefully — logged as `nan` instead of crashing

### Key Implementation Details

**GQA** — uses `repeat_interleave` to broadcast 2 K/V heads across 8 Q heads. This is exactly the mechanism LLaMA 2 uses to cut memory costs in production inference.

**Sigmoid Attention** — applies a `−log(T)` bias before sigmoid. Without this, sigmoid attention saturates at longer sequences (all values push toward 1), making the attention weights useless. The log bias keeps them in a useful range.

**MHA** — standard scaled dot-product attention with softmax, implemented exactly as in the original "Attention Is All You Need" paper.

### Output

- A printed table of inference times (ms) across all sequence lengths
- A printed table of GPU memory usage (MB) across all sequence lengths  
- A dark-themed dual plot saved as `attention_benchmark.png`

---

## Tech Stack

| Tool | Purpose |
|---|---|
| **PyTorch** | Building attention modules and running GPU benchmarks |
| **NumPy** | Averaging timing results across runs |
| **Matplotlib** | Plotting time and memory curves (dark theme) |
| **tabulate** | Clean formatted terminal output tables |
| **Jupyter Notebook** | Interactive cell-by-cell execution on Google Colab |

---

## Setup & Installation

### Run on Google Colab (Recommended)

1. Upload `attention-mechanism-on-pc.ipynb` to [colab.research.google.com](https://colab.research.google.com)
2. Set runtime to **GPU** → Runtime → Change runtime type → T4 GPU
3. Run All Cells → Runtime → Run all

All dependencies are installed automatically by the first cell (`!pip install tabulate -q`). PyTorch and NumPy are pre-installed on Colab.

### Run Locally

```bash
git clone https://github.com/your-username/attention-mechanisms-benchmark.git
cd attention-mechanisms-benchmark

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy matplotlib tabulate jupyter

jupyter notebook
```

Open `attention-mechanism-on-pc.ipynb` → Kernel → Restart & Run All

---

## Configuration

All settings are at the top of the notebook and easy to change:

```python
BATCH_SIZE   = 1     # sequences per batch
D_MODEL      = 512   # embedding dimension
NUM_HEADS    = 8     # attention heads (MHA and Sigmoid)
NUM_KV_HEADS = 2     # K/V heads for GQA only
WARMUP_RUNS  = 5     # ignored runs before timing
BENCH_RUNS   = 20    # timed runs to average
SEQ_LENGTHS  = [128, 256, 512, 1024, 2048]
```

---

## Results

> Run on Google Colab with NVIDIA T4 GPU (15 GB VRAM)

============================================================
Benchmarking | Batch=1, d_model=512, heads=8
GQA KV heads | 2
============================================================

[MHA]
  seq=  128 →    0.98 ms |    15.3 MB
  seq=  256 →    0.97 ms |    20.1 MB
  seq=  512 →    1.55 ms |    35.8 MB
  seq= 1024 →    2.93 ms |    92.4 MB
  seq= 2048 →    8.85 ms |   306.3 MB

[GQA]
  seq=  128 →    1.04 ms |    18.0 MB
  seq=  256 →    1.07 ms |    22.7 MB
  seq=  512 →    1.84 ms |    38.4 MB
  seq= 1024 →    2.75 ms |    95.0 MB
  seq= 2048 →    8.29 ms |   308.9 MB

[Sigmoid]
  seq=  128 →    1.00 ms |    22.2 MB
  seq=  256 →    1.01 ms |    27.9 MB
  seq=  512 →    1.62 ms |    48.9 MB
  seq= 1024 →    3.22 ms |   128.6 MB
  seq= 2048 →    9.99 ms |   439.0 MB

Benchmark complete!

## Screenshots

<img width="1298" height="451" alt="image" src="https://github.com/user-attachments/assets/56c1fc36-6e8c-4ca4-8f9e-8088ded48837" />


---

## Background

Built as part of a seminar on **Efficient Attention Mechanisms in Transformers** (B.Tech CSE, 2025). The O(n²) complexity of standard self-attention is the core bottleneck in scaling LLMs — doubling sequence length quadruples compute. Every major efficiency paper since 2019 (Sparse Attention, Linformer, FlashAttention, GQA, MLA) is solving this one problem.

The seminar presentation (`attention_seminar_final_VB.pptx`) covers the full history from Seq2Seq (2014) → Bahdanau Attention (2015) → Transformer (2017) → modern efficient variants.

---

## Author

**Vishwaraj Vikas Bhosale**  
B.Tech Computer Science & Engineering · PRN: 1032231758

---

## License

MIT License — free to use, modify, and share with attribution.
