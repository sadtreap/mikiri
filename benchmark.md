Intel Core i7-10700F · 1 CPU thread · `riichi-4p-2613` BF16 · Median latency, 3 × 60 calls

| Platform | Operation | Upstream [`c1d6fb4`](https://github.com/nanomena/mikiri/commit/c1d6fb4fe4d76a2f1bffefab60ea44ac331a0d9a) | Fork | Speedup |
|---|---|---:|---:|---:|
| Windows | Full KV probe | 39.82 ms | 16.77 ms | 2.37× |
| Windows | Advance with outcome | 60.12 ms | 21.84 ms | 2.75× |
| Linux (WSL2) | Full KV probe | 34.83 ms | 19.01 ms | 1.83× |
| Linux (WSL2) | Advance with outcome | 50.05 ms | 25.36 ms | 1.97× |
