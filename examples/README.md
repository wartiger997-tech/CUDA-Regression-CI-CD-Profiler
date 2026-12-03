# Example traces

## Real PyTorch trace

```bash
python examples/generate_trace.py --output /tmp/trace.json --device auto --steps 12
gpu-prof analyze /tmp/trace.json
```

`--device auto` uses CUDA when `torch.cuda.is_available()` is true, otherwise
CPU.  The script builds a small MLP, wraps the loop in
`torch.profiler.profile(..., schedule=..., profile_memory=True)` and calls
`export_chrome_trace`.

## Synthetic trace (no PyTorch / no GPU)

```bash
gpu-prof sample --synthetic --output /tmp/base.json --steps 8
gpu-prof sample --synthetic --output /tmp/cand.json --steps 8 --regression 1.2
gpu-prof check --baseline /tmp/base.json --candidate /tmp/cand.json
```

The synthetic generator emits the same event schema as `export_chrome_trace`
(`ProfilerStep#N`, `kernel`, `gpu_memcpy`, `cuda_runtime`, memory snapshots) and
is deterministic for a given seed.