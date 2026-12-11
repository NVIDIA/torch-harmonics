# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#

import os
import sys
import warnings

from setuptools import setup


def get_compile_args(module_name):
    """If user runs build with TORCH_HARMONICS_DEBUG=1 set, it will use debugging flags to build"""

    debug_mode = os.environ.get("TORCH_HARMONICS_DEBUG", "0") == "1"
    profile_mode = os.environ.get("TORCH_HARMONICS_PROFILE", "0") == "1"
    openmp_mode = os.getenv("TORCH_HARMONICS_ENABLE_OPENMP", "0") == "1"
    # TORCH_HARMONICS_NATIVE_CPU_ARCH=1: target the build host's CPU
    # (-march=native, -mtune=native). Unlocks AVX2/AVX-512 etc. on the local
    # machine. Do NOT enable for wheel builds — the resulting binary won't run
    # on older CPUs.
    native_cpu_arch_mode = os.getenv("TORCH_HARMONICS_NATIVE_CPU_ARCH", "0") == "1"

    cpp_extra_flags = []
    if openmp_mode:
        cpp_extra_flags.append("-fopenmp")
    if native_cpu_arch_mode:
        cpp_extra_flags.extend(["-march=native", "-mtune=native"])

    nvcc_extra_flags = []
    if profile_mode:
        nvcc_extra_flags.append("-lineinfo")
        nvcc_extra_flags.append("-Xptxas=-v")

    if debug_mode:
        print(f"WARNING: Compiling {module_name} with debugging flags")
        return {"cxx": ["-g", "-O0", "-Wall"], "nvcc": ["-g", "-G", "-O0"] + nvcc_extra_flags}
    else:
        if native_cpu_arch_mode:
            print(f"NOTE: Compiling {module_name} with release flags + -march=native (host-CPU optimized; not portable)")
        else:
            print(f"NOTE: Compiling {module_name} with release flags")
        return {"cxx": ["-O3", "-ffast-math", "-funroll-loops", "-DNDEBUG"] + cpp_extra_flags, "nvcc": ["-O3", "-DNDEBUG"] + nvcc_extra_flags}


def _torch_cuda_arch_list_has(arch: str) -> bool:
    """Return True if TORCH_CUDA_ARCH_LIST explicitly requests an arch suffix."""
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").lower()
    if not arch_list:
        return False

    normalized = arch_list.replace(";", " ").replace(",", " ")
    aliases = {
        "9.0a": ("9.0a", "9a", "sm_90a", "compute_90a"),
        "10.0a": ("10.0a", "10a", "sm_100a", "compute_100a"),
        # GB300 / Blackwell Ultra. Same tcgen05 kernel as 10.0a, but a separate
        # arch-conditional target: an sm_100a cubin will not load on sm_103.
        "10.3a": ("10.3a", "103a", "sm_103a", "compute_103a"),
    }
    return any(alias in normalized for alias in aliases[arch])


# The DISCO kernels that need an arch-specific target, built into extensions of their own, one per target
# family, compiled for exactly the requested targets of that family and nothing else. Their sources use
# instructions only those targets have (WGMMA on 9.0a, tcgen05 on 10.0a / 10.3a), and arch-specific images
# are not forward compatible: an sm_100a image does not load on a 10.3 device, nor on Rubin (10.7). So an
# extension is built when at least one of its targets is in TORCH_CUDA_ARCH_LIST, with one image per listed
# target, and reports those targets (its TARGETS attribute) so that torch_harmonics/disco/optimized/
# disco_arch.py selects it only on a matching device. Plain 9.0 / 10.0 / 10.0f targets build none of this.
#
# sm_120 / sm_121 (consumer Blackwell, and GB10 in DGX Spark) are deliberately absent: they have no TMEM and
# no tcgen05, so those devices take the arc kernels of the main extension.
_DISCO_ARCH_EXTENSIONS = {
    # extension: (targets, sources)
    "torch_harmonics.disco._C_sm90": (
        ("9.0a",),
        [
            "torch_harmonics/disco/optimized/disco_interface_sm90.cpp",
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd_dense_kpacked_sm90.cu",
            # the Hankel/Toeplitz tensor-core forward, the wgmma port of the sm_100a one (see disco_plan_hankel.py)
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd_hankel_sm90.cu",
            # the frequency-space arc scatter (experimental, see disco_plan_fft.py), shared with _C_sm100
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_bwd_fft.cu",
        ],
    ),
    "torch_harmonics.disco._C_sm100": (
        ("10.0a", "10.3a"),
        [
            "torch_harmonics/disco/optimized/disco_interface_sm100.cpp",
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd_dense_kpacked_sm100.cu",
            # the Hankel/Toeplitz tensor-core forward (see disco_plan_hankel.py)
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd_hankel_sm100.cu",
            # the frequency-space arc scatter (experimental, see disco_plan_fft.py), shared with _C_sm90
            "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_bwd_fft.cu",
        ],
    ),
}


# Sources a given nvcc release cannot compile, left out of their extension there: (major, minor) -> sources.
# The ops of a left-out source are then not registered, which the Python side already handles
# (disco_arch.hankel_forward_registered), so the extension is otherwise complete.
#
# CUDA 13.2 (V13.2.86): ptxas aborts on the Hankel/Toeplitz sm_100a / sm_103a forward with
# "(C7907) Internal compiler error", at any -O level that is of use. 12.8, 12.9, 13.0 and 13.4 compile it.
# The kernel is opt-in (TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL) and experimental, so the 13.2 build
# goes without it rather than without its CUDA version.
_NVCC_EXCLUDED_SOURCES = {
    (13, 2): {"torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd_hankel_sm100.cu"},
}


def _nvcc_version():
    """(major, minor) of the nvcc under CUDA_HOME, or None if it cannot be determined."""
    import re
    import subprocess

    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        return None
    try:
        out = subprocess.run([os.path.join(CUDA_HOME, "bin", "nvcc"), "--version"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.search(r"release (\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def get_disco_arch_extensions(CUDAExtension):
    """The extensions of _DISCO_ARCH_EXTENSIONS whose targets TORCH_CUDA_ARCH_LIST asks for."""
    flags = get_compile_args("disco")
    excluded = _NVCC_EXCLUDED_SOURCES.get(_nvcc_version(), set())
    modules = []
    for name, (targets, sources) in _DISCO_ARCH_EXTENSIONS.items():
        built = [t for t in targets if _torch_cuda_arch_list_has(t)]
        if not built:
            print(f"NOTE: skipping {name}: none of {', '.join(targets)} is in TORCH_CUDA_ARCH_LIST")
            continue
        for source in sorted(excluded.intersection(sources)):
            print(f"NOTE: {name} is built without {source}, which this nvcc cannot compile (see _NVCC_EXCLUDED_SOURCES)")
        sources = [s for s in sources if s not in excluded]
        sms = [t.replace(".", "") for t in built]
        print(f"Compiling {name} for {', '.join('sm_' + sm for sm in sms)}.")
        # explicit -gencode flags keep torch from adding the other TORCH_CUDA_ARCH_LIST targets
        gencode = [f"-gencode=arch=compute_{sm},code=sm_{sm}" for sm in sms]
        defines = [f"-DDISCO_TARGET_SM{sm.upper()}=1" for sm in sms]
        modules.append(
            CUDAExtension(
                name,
                sources,
                extra_compile_args={"cxx": flags.get("cxx", []) + defines, "nvcc": flags.get("nvcc", []) + defines + gencode},
            )
        )
    return modules


def get_helpers_compile_args(BUILD_CPP, BUILD_CUDA):
    return {
        "cxx": [
            f"-DBUILD_CPP={1 if BUILD_CPP else 0}",
            f"-DBUILD_CUDA={1 if BUILD_CUDA else 0}",
        ],
    }


def get_ext_modules():
    """Get list of extension modules to compile."""

    TORCH_HARMONICS_BUILD_CPP_EXTENSION = os.getenv("TORCH_HARMONICS_BUILD_CPP_EXTENSION", "0") == "1"
    TORCH_HARMONICS_BUILD_CUDA_EXTENSION = os.getenv("TORCH_HARMONICS_BUILD_CUDA_EXTENSION", "0") == "1"
    BUILD_CPP = BUILD_CUDA = False

    try:
        import torch

        print(f"setup.py with torch {torch.__version__}")
        from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

        print(f"Building with C++11 ABI = {torch._C._GLIBCXX_USE_CXX11_ABI}")
        print(f"Compile flag will be -D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}")

        BUILD_CPP = TORCH_HARMONICS_BUILD_CPP_EXTENSION or True
        BUILD_CUDA = TORCH_HARMONICS_BUILD_CUDA_EXTENSION or (torch.cuda.is_available() and (CUDA_HOME is not None))

        if BUILD_CUDA:
            print("CUDA extensions will be built")
        elif BUILD_CPP:
            print("CPU-only extensions will be built")

    except (ImportError, TypeError, AssertionError, AttributeError) as e:
        warnings.warn(f"PyTorch is not available, extensions will not be built: {e}")
        return [], {}

    ext_modules = []
    cmdclass = {}

    # Always build helper extensions (PyTorch is guaranteed to be available)
    print("Compiling helper routines for torch-harmonics.")
    ext_modules.append(
        CppExtension(
            "disco_helpers",
            [
                "torch_harmonics/disco/optimized/disco_helpers.cpp",
            ],
            extra_compile_args=get_helpers_compile_args(BUILD_CPP, BUILD_CUDA),
        )
    )

    ext_modules.append(
        CppExtension(
            "attention_helpers",
            [
                "torch_harmonics/attention/optimized/attention_helpers.cpp",
            ],
            extra_compile_args=get_helpers_compile_args(BUILD_CPP, BUILD_CUDA),
        )
    )

    # Always build main extensions
    # DISCO
    # Create a single extension that includes both CPU and CUDA code
    disco_sources = [
        "torch_harmonics/disco/optimized/disco_interface.cpp",
        "torch_harmonics/disco/optimized/kernels_cpu/regular/disco_cpu_fwd.cpp",
        "torch_harmonics/disco/optimized/kernels_cpu/regular/disco_cpu_bwd.cpp",
        # ragged (HEALPix and other non-product grids); mirrors kernels_cuda/ragged/
        "torch_harmonics/disco/optimized/kernels_cpu/ragged/disco_cpu_fwd_ragged.cpp",
        "torch_harmonics/disco/optimized/kernels_cpu/ragged/disco_cpu_bwd_ragged.cpp",
    ]

    if BUILD_CUDA:
        print("Compiling custom CUDA kernels for torch-harmonics.")
        disco_sources.extend(
            [
                "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_fwd.cu",
                "torch_harmonics/disco/optimized/kernels_cuda/regular/disco_cuda_bwd.cu",
                # the tensor-core kpacked forward is in the arch-specific extensions, see _DISCO_ARCH_EXTENSIONS
                # ragged (HEALPix and other non-product grids); see kernels_cuda/ragged/
                "torch_harmonics/disco/optimized/kernels_cuda/ragged/disco_cuda_fwd_ragged.cu",
                "torch_harmonics/disco/optimized/kernels_cuda/ragged/disco_cuda_bwd_ragged.cu",
            ]
        )
        ext_modules.append(CUDAExtension("torch_harmonics.disco._C", disco_sources, extra_compile_args=get_compile_args("disco")))
        ext_modules.extend(get_disco_arch_extensions(CUDAExtension))
    else:
        ext_modules.append(CppExtension("torch_harmonics.disco._C", disco_sources, extra_compile_args=get_compile_args("disco")))

    # ATTENTION
    # Create a single extension that includes both CPU and CUDA code
    attention_sources = [
        "torch_harmonics/attention/optimized/attention_interface.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/common/attention_cpu_permute.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/regular/attention_cpu_fwd.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/regular/attention_cpu_fwd_upsample.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/regular/attention_cpu_bwd.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/regular/attention_cpu_bwd_upsample.cpp",
        # ragged (HEALPix and other non-product grids); mirrors kernels_cuda/ragged/
        # rather than the regular CPU kernels, so both devices read the same arcs
        "torch_harmonics/attention/optimized/kernels_cpu/ragged/attention_cpu_fwd_ragged.cpp",
        "torch_harmonics/attention/optimized/kernels_cpu/ragged/attention_cpu_bwd_ragged.cpp",
    ]

    if BUILD_CUDA:
        print("Compiling attention CUDA kernels for torch-harmonics.")
        attention_sources.extend(
            [
                "torch_harmonics/attention/optimized/kernels_cuda/common/attention_cuda_utils.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_fwd.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_bwd.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_fwd_upsample.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_bwd_upsample.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_fwd_ring.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_bwd_ring.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_fwd_ring_upsample.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/regular/attention_cuda_bwd_ring_upsample.cu",
                # ragged (HEALPix and other non-product grids); see kernels_cuda/ragged/
                "torch_harmonics/attention/optimized/kernels_cuda/ragged/attention_cuda_fwd_ragged.cu",
                "torch_harmonics/attention/optimized/kernels_cuda/ragged/attention_cuda_bwd_ragged.cu",
            ]
        )
        ext_modules.append(CUDAExtension("torch_harmonics.attention._C", attention_sources, extra_compile_args=get_compile_args("attention")))
    else:
        ext_modules.append(CppExtension("torch_harmonics.attention._C", attention_sources, extra_compile_args=get_compile_args("attention")))
    cmdclass["build_ext"] = BuildExtension

    return ext_modules, cmdclass


if __name__ == "__main__":

    ext_modules, cmdclass = get_ext_modules()

    if not ext_modules:
        # Allow metadata-only phase to proceed; fail loudly if this is an actual build attempt
        if any(arg in sys.argv for arg in ("build_ext", "build", "install", "bdist_wheel")):
            raise RuntimeError("PyTorch is required to build torch-harmonics extensions. Please install PyTorch first.")

    # Package metadata and dependencies live in pyproject.toml (PEP 621).
    setup(
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        zip_safe=False,  # required for extensions
    )
