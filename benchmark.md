## CPU inference

`riichi-4p-2613` · 800 M-League frames · 1 frame per call · Outcome enabled

Linux · GCC 14 · 1 CPU thread · Median of 3 runs · Speedup vs. upstream BF16

| CPU | Upstream BF16 [`c1d6fb4`](https://github.com/nanomena/mikiri/commit/c1d6fb4fe4d76a2f1bffefab60ea44ac331a0d9a) | Fork BF16 | Fork Lite |
|---|---:|---:|---:|
| Ryzen 9 9900X | 11.16 s | 7.12 s (1.57×) | 2.79 s (4.00×) |
| Ryzen 5 9600X | 10.98 s | 7.11 s (1.54×) | 2.84 s (3.86×) |
| Ryzen 7 7800X3D | 16.27 s | 12.67 s (1.28×) | 5.02 s (3.24×) |
| Core Ultra 5 250KF Plus | 18.55 s | 9.96 s (1.86×) | 5.15 s (3.60×) |
| Core i7-13700 | 19.68 s | 10.74 s (1.83×) | 5.71 s (3.45×) |
| Core i5-11400 | 21.11 s | 15.45 s (1.37×) | 6.17 s (3.42×) |
| Core i5-12400F | 22.63 s | 12.38 s (1.83×) | 6.65 s (3.40×) |
| Ryzen 5 5600X | 23.55 s | 12.98 s (1.81×) | 7.97 s (2.96×) |
| Core i5-8500 | 31.95 s | 15.67 s (2.04×) | 11.16 s (2.86×) |
| Ryzen 5 3600 | 32.36 s | 17.94 s (1.80×) | 13.56 s (2.39×) |
| GB10 Cortex-X925 | 39.17 s | 14.17 s (2.76×) | 5.60 s (6.99×) |
| GB10 Cortex-A725 | 68.78 s | 42.11 s (1.63×) | 17.08 s (4.03×) |

## MJAI replay

`riichi-4p-2613` · 800 M-League events (765 frames, 115 decisions) · Outcome enabled · Median of 3 runs after initialization

| Platform | API | BF16 | Lite |
|---|---|---:|---:|
| Ryzen 9 9900X · Linux · 1 CPU thread | `feed` | 6.94 s | 2.81 s |
| RTX 4090 · Windows · Chrome 159 · WebGPU | `feed` | 7.03 s | — |
| RTX 4090 · Windows · Chrome 159 · WebGPU | `analyzeLog` | 2.58 s | — |

## Lite models

Top-1 agreement measures how often Lite and BF16 chose the same action when at least two actions were legal.

| Model | BF16 | Lite | Size reduction | Dataset | Top-1 agreement |
|---|---:|---:|---:|---|---:|
| 4p | 49.10 MiB | 23.54 MiB | 52.1% | M-League | 99.949% (237,429/237,550) |
| 4p-H | 49.10 MiB | 24.33 MiB | 50.5% | M-League | 99.956% (237,445/237,550) |
| 3p | 48.44 MiB | 23.97 MiB | 50.5% | RiichiEnv self-play | 99.968% (50,021/50,037) |

## Single-call latency at `b0ed775`

Intel Core i7-10700F · 1 CPU thread · `riichi-4p-2613` BF16 · Median latency, 3 × 60 calls

| Platform | Operation | Upstream [`c1d6fb4`](https://github.com/nanomena/mikiri/commit/c1d6fb4fe4d76a2f1bffefab60ea44ac331a0d9a) | Fork | Speedup |
|---|---|---:|---:|---:|
| Windows | Full KV probe | 39.82 ms | 16.77 ms | 2.37× |
| Windows | Advance with outcome | 60.12 ms | 21.84 ms | 2.75× |
| Linux (WSL2) | Full KV probe | 34.83 ms | 19.01 ms | 1.83× |
| Linux (WSL2) | Advance with outcome | 50.05 ms | 25.36 ms | 1.97× |
