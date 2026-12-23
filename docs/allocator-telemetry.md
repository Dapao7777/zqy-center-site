# CUDA Allocator Telemetry Schema

`harness/memory_telemetry.py` emits a compact JSON payload per measurement window:

```json
{
  "label": "train_step_peak",
  "device": "cuda:0",
  "allocated_peak_mib": 8640.25,
  "reserved_peak_mib": 9472.00,
  "allocated_current_mib": 2110.50,
  "cuda_active": true
}
```

## Field Definitions

| Field | Description |
| --- | --- |
| `label` | Stage identifier (e.g., `warmup`, `train_step_peak`, `eval_peak`). |
| `device` | Active execution device (`cuda:<idx>` or `cpu` when running non-CUDA unit checks). |
| `allocated_peak_mib` | `torch.cuda.max_memory_allocated` in MiB after synchronizing and resetting peak stats at window start. |
| `reserved_peak_mib` | `torch.cuda.max_memory_reserved` in MiB (captures caching-allocator fragmentation separately). |
| `allocated_current_mib` | Live allocated tensor bytes at capture time. |
| `cuda_active` | Whether CUDA telemetry was collected on an initialized GPU device. |
