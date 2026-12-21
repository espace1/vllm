# SPDX-License-Identifier: Apache-2.0
"""Compare the legacy Triton swap-block launch with the occupancy-derived
default on one device (for example H100 PCIe).

The benchmark is meant to answer: on a large batch of small (8 KiB)
CPU->GPU descriptors, does the device-derived grid (``10%`` of the resident
block slots, ``num_warps=8``) improve copy time, and how much does it slow a
4096x4096 bf16 GEMM running concurrently on another stream?

It runs for a few seconds and needs roughly
``page * n_desc * 2`` bytes on the host (pinned) and on the device.

Usage (on a branch that contains the device-aware grid, e.g.
``perf/kv-offload-triton-swap-grid``):

    python benchmarks/kv_offload/bench_swap_grid.py
    python benchmarks/kv_offload/bench_swap_grid.py --page 8192 --n-desc 32768
    python benchmarks/kv_offload/bench_swap_grid.py --grids 12:4,new:8,48:8
"""

from __future__ import annotations

import argparse
import statistics
import threading

import torch

from vllm.v1.kv_offload.cpu.platforms.cuda import _swap_blocks_kernel


def _parse_grids(spec: str, new_grid: int) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if item in ("legacy", "new"):
            name = item
            grid, warps = (12, 4) if item == "legacy" else (new_grid, 8)
        else:
            parts = item.split(":")
            grid = int(parts[0])
            warps = int(parts[1]) if len(parts) > 1 else 8
            name = f"grid={grid}"
        out.append((name, grid, warps))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", type=int, default=8 * 1024)
    parser.add_argument("--n-desc", type=int, default=32768)
    parser.add_argument("--bytes-per-chunk", type=int, default=8192)
    parser.add_argument("--copy-iters", type=int, default=20)
    parser.add_argument("--gemm-iters", type=int, default=100)
    parser.add_argument("--gemm-size", type=int, default=4096)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--grids",
        default="legacy,new",
        help="comma separated list of legacy|new|<int>[:warps]",
    )
    parser.add_argument(
        "--no-gemm",
        action="store_true",
        help="skip the concurrent GEMM interference measurement",
    )
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    sm = props.multi_processor_count
    tpsm = props.max_threads_per_multi_processor
    new_grid = max(1, int(0.1 * sm * max(1, tpsm // (32 * 8))))
    print(
        f"{props.name}: SMs={sm} threads/SM={tpsm} "
        f"legacy=(12, 4) new=({new_grid}, 8)",
        flush=True,
    )

    page = args.page
    n_desc = args.n_desc
    src = torch.randint(0, 255, (n_desc * page,), dtype=torch.uint8, pin_memory=True)
    dst = torch.empty(n_desc * page, dtype=torch.uint8, device="cuda")
    perm = torch.randperm(n_desc)
    src_addrs = (src.data_ptr() + perm * page).to(torch.int64).cuda()
    dst_addrs = (dst.data_ptr() + torch.arange(n_desc) * page).to(torch.int64).cuda()
    sizes = torch.full((n_desc,), page, dtype=torch.int64, device="cuda")

    def launch(grid: int, warps: int) -> None:
        _swap_blocks_kernel[(min(grid, n_desc),)](
            src_addrs,
            dst_addrs,
            sizes,
            n_desc,
            BYTES_PER_CHUNK=args.bytes_per_chunk,
            num_warps=warps,
        )

    def copy_ms(grid: int, warps: int) -> float:
        for _ in range(2):
            launch(grid, warps)
        torch.cuda.synchronize()
        times = []
        for _ in range(args.copy_iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launch(grid, warps)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return statistics.median(times)

    grids = _parse_grids(args.grids, new_grid)

    if args.no_gemm:
        for name, grid, warps in grids:
            ms = copy_ms(grid, warps)
            gb = n_desc * page / (ms / 1e3) / 2**30
            print(f"{name:>10s} grid={grid:3d} warps={warps}: copy {ms:7.2f} ms {gb:6.1f} GiB/s")
        return

    a = torch.randn(args.gemm_size, args.gemm_size, dtype=torch.bfloat16, device="cuda")

    def gemm_ms(grid: int | None = None, warps: int | None = None) -> float:
        stop = threading.Event()
        thread = None
        if grid is not None and warps is not None:
            copy_stream = torch.cuda.Stream()

            def pump() -> None:
                with torch.cuda.stream(copy_stream):
                    while not stop.is_set():
                        launch(grid, warps)

            thread = threading.Thread(target=pump, daemon=True)
            thread.start()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.gemm_iters):
            torch.mm(a, a)
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end)
        if thread is not None:
            stop.set()
            thread.join()
            torch.cuda.synchronize()
        return elapsed

    # Warm up the GEMM (cuBLAS workspace / kernel selection).
    gemm_ms()
    torch.cuda.synchronize()
    base = gemm_ms()
    print(f"GEMM base: {base:.2f} ms for {args.gemm_iters} iters", flush=True)
    for name, grid, warps in grids:
        ms = copy_ms(grid, warps)
        gb = n_desc * page / (ms / 1e3) / 2**30
        slow = (gemm_ms(grid, warps) / base - 1) * 100
        print(
            f"{name:>10s} grid={grid:3d} warps={warps}: copy {ms:7.2f} ms "
            f"{gb:6.1f} GiB/s | GEMM {slow:+5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
