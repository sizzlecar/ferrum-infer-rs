"""Generate the SM121a CUDA device module with build-time CuTe DSL tools."""
import argparse
import hashlib
import importlib.metadata
import tempfile
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import DumpDir
from flashinfer import _build_meta
from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_sm120


def export(destination):
    if _build_meta.__git_commit__ != "ebf047a43bf84a2d0a635d25c697b51f4addded9":
        raise ValueError("GDN prefill requires the pinned FlashInfer 0.7.6 source")
    if importlib.metadata.version("nvidia-cutlass-dsl") != "4.8.0":
        raise ValueError("GDN prefill requires CuTe DSL 4.8.0")
    digest = hashlib.sha256(Path(delta_rule_sm120.__file__).read_bytes()).hexdigest()
    if digest != "6d076a0f8bda5bdf5273091d511cfd2b2f3afa19e4e4de956cb6f914974aaa4a":
        raise ValueError("GDN prefill source differs from the pinned revision")

    # CuTe derives its launch ABI from these dynamic row extents and static
    # head layout. All tensors are fake descriptors. No CUDA device is needed.
    make = cute.runtime.make_fake_tensor
    rows = cute.sym_int32(symbol="rows")
    seqs = cute.sym_int32(symbol="seqs")
    q = make(cutlass.BFloat16, (rows, 128, 16), (2048, 1, 128), assumed_align=16)
    k = make(cutlass.BFloat16, (128, rows, 16), (1, 2048, 128), assumed_align=16)
    v = make(cutlass.BFloat16, (128, rows, 32), (1, 4096, 128), assumed_align=16)
    gates = make(cutlass.Float32, (cute.sym_int32(symbol="gate_elements"),), (1,), assumed_align=16)
    state = make(cutlass.Float32, (seqs, 32, 128, 128), (524288, 16384, 128, 1), assumed_align=16)
    workspace = make(cutlass.Uint8, (cute.sym_int32(symbol="scratch_bytes"),), (1,), assumed_align=128)
    bounds = make(cutlass.Int32, (cute.sym_int32(symbol="n_bounds"),), (1,), assumed_align=8)
    kernel = delta_rule_sm120._get_prefill_kernel(
        True, True, True, False, cutlass.BFloat16, torch.float32, torch.float32,
        torch.float32, False, torch.int32, None, None, None, None,
    )
    args = [q, k, v, v, gates, gates, state, state, None, None, None,
            workspace, workspace, bounds, cutlass.Float32(1),
            *(cutlass.Int32(n) for n in (16, 16, 32, 32, 1, 1, 0)),
            None, None, None, 32, cute.runtime.make_fake_stream()]
    with tempfile.TemporaryDirectory() as tmp:
        options = (cute.GPUArch("sm_121a"), cute.EnableTVMFFI(True), cute.KeepCUBIN(True), DumpDir(tmp))
        cute.compile[options](kernel, *args, no_jit_engine=True)
        image, = Path(tmp).glob("*.cubin")
        binary = image.read_bytes()
    with destination.open("x") as out:
        for start in range(0, len(binary), 24):
            out.write(",".join(f"0x{byte:02x}" for byte in binary[start:start + 24]) + ",\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
