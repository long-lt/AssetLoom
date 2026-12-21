"""Hardware probe and game-art image model recommender for AssetLoom.

Reads real host hardware (OS, CPU, RAM, GPU, VRAM, free disk) without mocking
or fabricating metrics, then recommends local Diffusers image models and safe
memory flags tailored to the detected PC configuration and game art style.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_STYLES: Dict[str, Dict[str, str]] = {
    "cel_shading": {
        "label": "Cartoon Cel-Shading (viền dày, mảng màu rõ)",
        "game_fit": "Phù hợp sprite 2D mobile, nhân vật hành động dễ đọc ở 128–256px.",
    },
    "painterly": {
        "label": "Vẽ tay Painterly (viền mảnh, bóng mềm)",
        "game_fit": "Phù hợp tranh thẻ tướng, chân dung, phong cách cổ trang/sử thi (như SVHK).",
    },
    "chibi": {
        "label": "Chibi (tỉ lệ 2–3 đầu)",
        "game_fit": "Phù hợp game chiến thuật/gacha ô nhỏ 128–256px, đầu lớn dễ nhận diện.",
    },
    "pixel_art": {
        "label": "Pixel Art / Retro Sprite",
        "game_fit": "Sinh concept sạch rồi thu nhỏ nearest-neighbor / tinh chỉnh bảng màu.",
    },
}


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_cores: int
    ram_gb: Optional[float]
    free_disk_gb: float
    backend: str  # cuda | mps | rocm | cpu
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    is_unified_memory: bool = False
    detection_sources: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelRecommendation:
    model_id: str
    display_name: str
    tier_fit: str  # recommended | alternative | fallback
    precision: str
    resolution: List[int]
    steps: int
    memory_flags: List[str]
    min_vram_gb: float
    min_ram_gb: float
    disk_gb: float
    commercial_license: str
    reason: str
    style_note: str


def _run_cmd(args: List[str], timeout: float = 3.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out if out else None


def _detect_cpu_name(os_name: str) -> Tuple[str, Optional[str]]:
    if os_name == "Darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand, "sysctl"
    elif os_name == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name") and ":" in line:
                        return line.split(":", 1)[1].strip(), "/proc/cpuinfo"
            except OSError:
                pass
    proc = platform.processor().strip()
    return (proc or platform.machine() or "Unknown CPU"), "platform"


def _detect_ram_gb(os_name: str) -> Tuple[Optional[float], Optional[str]]:
    if os_name == "Darwin":
        raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            return round(int(raw) / (1024 ** 3), 1), "sysctl"
    elif os_name == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 1), "/proc/meminfo"
            except (OSError, ValueError, IndexError):
                pass
    elif os_name == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024 ** 3), 1), "win32_api"
        except Exception:
            pass
    return None, None


def _detect_nvidia_gpu() -> Optional[Tuple[str, float, str]]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None
    best: Optional[Tuple[str, float]] = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            vram_gb = round(float(parts[1]) / 1024.0, 1)
        except ValueError:
            continue
        if best is None or vram_gb > best[1]:
            best = (parts[0], vram_gb)
    if best is None:
        return None
    return best[0], best[1], "nvidia-smi"


def _detect_rocm_gpu() -> Optional[Tuple[str, Optional[float], str]]:
    out = _run_cmd(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not out:
        return None
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    for card in data.values():
        if not isinstance(card, dict):
            continue
        name = str(card.get("Card Series") or card.get("Card model") or "AMD ROCm GPU")
        total_bytes = card.get("VRAM Total Memory (B)")
        vram_gb: Optional[float] = None
        if total_bytes is not None:
            try:
                vram_gb = round(int(total_bytes) / (1024 ** 3), 1)
            except (TypeError, ValueError):
                vram_gb = None
        return name, vram_gb, "rocm-smi"
    return None


def _detect_apple_gpu(ram_gb: Optional[float]) -> Optional[Tuple[str, Optional[float], str]]:
    raw = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=5.0)
    if raw:
        try:
            payload = json.loads(raw)
            displays = payload.get("SPDisplaysDataType") or []
            for gpu in displays:
                if not isinstance(gpu, dict):
                    continue
                name = str(gpu.get("sppci_model") or gpu.get("_name") or "Apple Silicon GPU")
                cores = gpu.get("sppci_cores")
                if cores:
                    name = f"{name} ({cores}-core GPU)"
                return name, ram_gb, "system_profiler"
        except json.JSONDecodeError:
            pass
    return "Apple Silicon GPU (MPS)", ram_gb, "platform_arm64"


def _detect_torch_gpu() -> Optional[Tuple[str, str, Optional[float], str]]:
    try:
        import torch  # type: ignore
    except Exception:
        return None
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024 ** 3), 1)
            return "cuda", str(props.name), vram_gb, "torch.cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon GPU (MPS)", None, "torch.mps"
    except Exception:
        return None
    return None


def probe_hardware(work_dir: Optional[Path] = None) -> HardwareProfile:
    """Detect real host hardware specs using OS tools (no fabricated numbers)."""
    os_name = platform.system()
    os_version = platform.release()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 1
    sources: List[str] = []
    warnings: List[str] = []

    cpu_name, cpu_src = _detect_cpu_name(os_name)
    if cpu_src:
        sources.append(cpu_src)

    ram_gb, ram_src = _detect_ram_gb(os_name)
    if ram_src and ram_src not in sources:
        sources.append(ram_src)

    disk_target = work_dir if work_dir is not None else Path.cwd()
    free_disk_gb = round(shutil.disk_usage(disk_target).free / (1024 ** 3), 1)

    backend = "cpu"
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    is_unified_memory = False

    nv = _detect_nvidia_gpu()
    if nv is not None:
        gpu_name, vram_gb, src = nv
        backend = "cuda"
        sources.append(src)
    else:
        rocm = _detect_rocm_gpu()
        if rocm is not None:
            gpu_name, vram_gb, src = rocm
            backend = "rocm"
            sources.append(src)
        elif os_name == "Darwin" and arch.lower() in {"arm64", "aarch64"}:
            ap = _detect_apple_gpu(ram_gb)
            if ap is not None:
                gpu_name, vram_gb, src = ap
                backend = "mps"
                is_unified_memory = True
                sources.append(src)
        else:
            tg = _detect_torch_gpu()
            if tg is not None:
                backend, gpu_name, vram_gb, src = tg
                if backend == "mps":
                    vram_gb = ram_gb
                    is_unified_memory = True
                sources.append(src)

    if free_disk_gb < 15.0:
        warnings.append(
            f"Ổ đĩa chỉ còn trống {free_disk_gb} GB; tải trọng số SDXL (~7 GB) hoặc FLUX (~12–24 GB) có thể thiếu dung lượng."
        )
    if backend == "cpu":
        warnings.append(
            "Không phát hiện GPU CUDA/ROCm/MPS. Sinh ảnh trên CPU sẽ rất chậm; nên kết nối GPU Worker PC (CUDA) theo kiến trúc D1."
        )
    elif backend == "mps":
        warnings.append(
            "Apple Silicon (MPS) dùng bộ nhớ hợp nhất (Unified Memory): ổn cho concept/pilot đơn lẻ, nhưng lô lớn (10–166 nhân vật) nên đẩy sang PC CUDA để đạt tốc độ cao hơn."
        )
    elif backend == "cuda" and vram_gb is not None and vram_gb < 6.0:
        warnings.append(
            f"VRAM GPU hiện tại ({vram_gb} GB) thấp hơn mức tối ưu cho SDXL; nên ưu tiên SD 1.5 ở 512×512 để tránh tràn VRAM (OOM)."
        )

    return HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        free_disk_gb=free_disk_gb,
        backend=backend,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        is_unified_memory=is_unified_memory,
        detection_sources=sources,
        warnings=warnings,
    )


def _style_tip(style: str, family: str) -> str:
    if style == "cel_shading":
        if family == "flux":
            return "Thêm từ khóa 'bold ink outline, flat cel-shaded colors, clean 2D game sprite sheet' để giữ viền dày rõ ở 128–256px."
        return "Ưu tiên SDXL/SD1.5 kèm prompt nhấn mạnh viền dày, mảng màu phẳng, nền trung tính; rất dễ kiểm soát pose bằng ControlNet."
    if style == "painterly":
        if family == "flux":
            return "FLUX bám chi tiết trang phục cổ trang & đạo cụ rất tốt; nên giữ ánh sáng studio dịu để đồng bộ giữa thẻ tướng và sprite."
        return "Hợp với phong cách vẽ tay bóng mềm (như SVHK); dễ tinh chỉnh sắc độ và giữ nhất quán nhân vật khi chuyển pose."
    if style == "chibi":
        return "Khóa tỉ lệ '2-head chibi proportion, oversized head, simple readable silhouette' để không bị mất chi tiết khi thu về 128px."
    return "Sinh ảnh gốc nền phẳng rồi downscale nearest-neighbor + giới hạn bảng màu (quantize palette) để ra pixel art sắc nét."


def _classify_tier(hw: HardwareProfile) -> Tuple[str, str]:
    if hw.backend in {"cuda", "rocm"}:
        vram = hw.vram_gb or 0.0
        if vram >= 16.0:
            return "high_gpu", f"GPU cao cấp ({vram} GB VRAM) — chạy mượt SDXL FP16 và FLUX không cần offload nặng."
        if vram >= 10.0:
            return "mid_gpu", f"GPU tầm trung ({vram} GB VRAM, tương đương RTX 3060 12 GB) — chuẩn cho SDXL FP16 + CPU offload."
        if vram >= 6.0:
            return "entry_gpu", f"GPU phổ thông ({vram} GB VRAM) — ưu tiên SD 1.5 FP16 hoặc SDXL bật sequential offload + VAE tiling."
        return "low_gpu", f"GPU VRAM thấp ({vram} GB) — chỉ nên chạy SD 1.5 ở 512×512 với slicing."
    if hw.backend == "mps":
        ram = hw.ram_gb or 0.0
        if ram >= 32.0:
            return "apple_high", f"Apple Silicon bộ nhớ hợp nhất lớn ({ram} GB) — chạy tốt SDXL FP16 và FLUX lượng tử hóa trên MPS."
        if ram >= 16.0:
            return "apple_mid", f"Apple Silicon {ram} GB Unified Memory — chạy ổn SDXL FP16 với attention slicing & VAE tiling."
        return "apple_low", f"Apple Silicon {ram} GB Unified Memory — nên dùng SD 1.5 FP16 (512×512) để tránh swap RAM."
    return "cpu_only", "Không có GPU tăng tốc — chỉ nên thử nghiệm đơn lẻ với model nhẹ (SD 1.5 / LCM) hoặc kết nối GPU Worker rời."


def recommend_models(hw: HardwareProfile, style: str = "cel_shading") -> Dict[str, Any]:
    """Return structured model recommendations tailored to real hardware and game style."""
    if style not in SUPPORTED_STYLES:
        raise ValueError(f"Unsupported style: {style}. Allowed: {', '.join(SUPPORTED_STYLES)}")

    tier_id, tier_summary = _classify_tier(hw)
    ram = hw.ram_gb or 0.0
    recs: List[ModelRecommendation] = []

    if tier_id == "high_gpu":
        recs.append(
            ModelRecommendation(
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                display_name="SDXL Base 1.0 (FP16 Full VRAM)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[1024, 1024],
                steps=28,
                memory_flags=["enable_vae_slicing"],
                min_vram_gb=12.0,
                min_ram_gb=16.0,
                disk_gb=7.0,
                commercial_license="CreativeML Open RAIL++-M (được phép dùng thương mại, kiểm tra điều khoản đầu ra).",
                reason=f"GPU {hw.gpu_name} ({hw.vram_gb} GB VRAM) nạp trọn SDXL FP16 vào VRAM, tốc độ cao và hỗ trợ tốt ControlNet/IP-Adapter cho khóa nhân vật game 2D.",
                style_note=_style_tip(style, "sdxl"),
            )
        )
        recs.append(
            ModelRecommendation(
                model_id="black-forest-labs/FLUX.1-schnell",
                display_name="FLUX.1 [schnell] (BF16 / NF4)",
                tier_fit="alternative",
                precision="bf16" if (hw.vram_gb or 0) >= 24.0 else "nf4_4bit",
                resolution=[1024, 1024],
                steps=4,
                memory_flags=["enable_model_cpu_offload"] if (hw.vram_gb or 0) < 24.0 else [],
                min_vram_gb=16.0,
                min_ram_gb=24.0,
                disk_gb=24.0,
                commercial_license="Apache 2.0 (thương mại tự do, phù hợp dự án game thương mại).",
                reason="Bám prompt phức tạp (đạo cụ, phục trang, bố cục) vượt trội chỉ trong 4 bước; rất mạnh để tạo concept master/card art.",
                style_note=_style_tip(style, "flux"),
            )
        )
    elif tier_id == "mid_gpu":
        recs.append(
            ModelRecommendation(
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                display_name="SDXL Base 1.0 (FP16 + CPU Offload)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[640, 896],
                steps=25,
                memory_flags=["enable_model_cpu_offload", "enable_vae_slicing"],
                min_vram_gb=10.0,
                min_ram_gb=16.0,
                disk_gb=7.0,
                commercial_license="CreativeML Open RAIL++-M (được phép dùng thương mại).",
                reason=f"Khớp cấu hình chuẩn Phase 0 ({hw.gpu_name}, {hw.vram_gb} GB VRAM); giữ đỉnh VRAM an toàn dưới 10 GB và cho ảnh sắc nét cho cả concept lẫn sprite.",
                style_note=_style_tip(style, "sdxl"),
            )
        )
        recs.append(
            ModelRecommendation(
                model_id="black-forest-labs/FLUX.1-schnell",
                display_name="FLUX.1 [schnell] (NF4 4-bit + CPU Offload)",
                tier_fit="alternative",
                precision="nf4_4bit",
                resolution=[768, 1024],
                steps=4,
                memory_flags=["quantize_nf4", "enable_model_cpu_offload", "enable_vae_tiling"],
                min_vram_gb=10.0,
                min_ram_gb=16.0,
                disk_gb=16.0,
                commercial_license="Apache 2.0 (thương mại tự do).",
                reason="Lựa chọn thay thế khi cần bám prompt chi tiết hơn SDXL; yêu cầu lượng tử hóa 4-bit (bitsandbytes/GGUF) và RAM >= 16 GB.",
                style_note=_style_tip(style, "flux"),
            )
        )
    elif tier_id == "entry_gpu":
        vram = hw.vram_gb or 6.0
        if vram >= 8.0:
            recs.append(
                ModelRecommendation(
                    model_id="stabilityai/stable-diffusion-xl-base-1.0",
                    display_name="SDXL Base 1.0 (FP16 + Sequential Offload)",
                    tier_fit="recommended",
                    precision="fp16",
                    resolution=[640, 896],
                    steps=22,
                    memory_flags=["enable_sequential_cpu_offload", "enable_vae_tiling", "enable_attention_slicing"],
                    min_vram_gb=8.0,
                    min_ram_gb=16.0,
                    disk_gb=7.0,
                    commercial_license="CreativeML Open RAIL++-M (được phép dùng thương mại).",
                    reason=f"Với {vram} GB VRAM, SDXL vẫn chạy được chất lượng cao khi bật sequential offload và VAE tiling (đánh đổi tốc độ chậm hơn máy 12 GB).",
                    style_note=_style_tip(style, "sdxl"),
                )
            )
        recs.append(
            ModelRecommendation(
                model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                display_name="Stable Diffusion 1.5 (FP16 — Nhẹ & Nhanh)",
                tier_fit="recommended" if vram < 8.0 else "alternative",
                precision="fp16",
                resolution=[512, 512],
                steps=25,
                memory_flags=["enable_attention_slicing", "enable_vae_slicing"],
                min_vram_gb=4.0,
                min_ram_gb=8.0,
                disk_gb=4.5,
                commercial_license="CreativeML Open RAIL-M (được phép dùng thương mại).",
                reason=f"Tối ưu cho GPU {vram} GB VRAM khi cần tạo nhanh nhiều biến thể sprite kích thước 128–256px mà không lo tràn bộ nhớ.",
                style_note=_style_tip(style, "sd15"),
            )
        )
    elif tier_id == "low_gpu":
        recs.append(
            ModelRecommendation(
                model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                display_name="Stable Diffusion 1.5 (FP16 Tiết kiệm VRAM)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[512, 512],
                steps=20,
                memory_flags=["enable_sequential_cpu_offload", "enable_attention_slicing", "enable_vae_tiling"],
                min_vram_gb=4.0,
                min_ram_gb=8.0,
                disk_gb=4.5,
                commercial_license="CreativeML Open RAIL-M (được phép dùng thương mại).",
                reason="Phù hợp nhất cho GPU dưới 6 GB VRAM; hạn chế tối đa lỗi Out-Of-Memory.",
                style_note=_style_tip(style, "sd15"),
            )
        )
    elif tier_id == "apple_high":
        recs.append(
            ModelRecommendation(
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                display_name="SDXL Base 1.0 (FP16 trên Apple MPS)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[768, 1024],
                steps=25,
                memory_flags=["enable_vae_slicing", "enable_attention_slicing"],
                min_vram_gb=16.0,
                min_ram_gb=24.0,
                disk_gb=7.0,
                commercial_license="CreativeML Open RAIL++-M (được phép dùng thương mại).",
                reason=f"Máy Mac {hw.cpu_name} có {hw.ram_gb} GB bộ nhớ hợp nhất, đủ chạy mượt SDXL FP16 trên MPS cho concept và kiểm thử phong cách.",
                style_note=_style_tip(style, "sdxl"),
            )
        )
        recs.append(
            ModelRecommendation(
                model_id="black-forest-labs/FLUX.1-schnell",
                display_name="FLUX.1 [schnell] (4-bit/FP16 trên MPS)",
                tier_fit="alternative",
                precision="fp16",
                resolution=[768, 1024],
                steps=4,
                memory_flags=["enable_vae_tiling"],
                min_vram_gb=24.0,
                min_ram_gb=32.0,
                disk_gb=24.0,
                commercial_license="Apache 2.0 (thương mại tự do).",
                reason="Tận dụng Unified Memory lớn trên Apple Silicon để chạy FLUX nhanh trong 4 bước cho tranh thẻ/concept chính.",
                style_note=_style_tip(style, "flux"),
            )
        )
    elif tier_id == "apple_mid":
        recs.append(
            ModelRecommendation(
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                display_name="SDXL Base 1.0 (FP16 + MPS Slicing)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[640, 896],
                steps=22,
                memory_flags=["enable_attention_slicing", "enable_vae_tiling"],
                min_vram_gb=12.0,
                min_ram_gb=16.0,
                disk_gb=7.0,
                commercial_license="CreativeML Open RAIL++-M (được phép dùng thương mại).",
                reason=f"Máy Mac {hw.ram_gb} GB Unified Memory chạy được SDXL ở 640×896 khi bật VAE tiling để tránh áp lực bộ nhớ; nên đóng bớt ứng dụng nặng khi sinh ảnh.",
                style_note=_style_tip(style, "sdxl"),
            )
        )
        recs.append(
            ModelRecommendation(
                model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                display_name="Stable Diffusion 1.5 (FP16 trên MPS — Nhanh hơn)",
                tier_fit="alternative",
                precision="fp16",
                resolution=[512, 512],
                steps=20,
                memory_flags=["enable_attention_slicing"],
                min_vram_gb=8.0,
                min_ram_gb=8.0,
                disk_gb=4.5,
                commercial_license="CreativeML Open RAIL-M (được phép dùng thương mại).",
                reason="Tốc độ nhanh hơn đáng kể trên MPS 16 GB khi cần thử nhanh dáng chibi/pixel-art kích thước nhỏ.",
                style_note=_style_tip(style, "sd15"),
            )
        )
    elif tier_id == "apple_low":
        recs.append(
            ModelRecommendation(
                model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                display_name="Stable Diffusion 1.5 (FP16 trên MPS)",
                tier_fit="recommended",
                precision="fp16",
                resolution=[512, 512],
                steps=20,
                memory_flags=["enable_attention_slicing", "enable_vae_tiling"],
                min_vram_gb=6.0,
                min_ram_gb=8.0,
                disk_gb=4.5,
                commercial_license="CreativeML Open RAIL-M (được phép dùng thương mại).",
                reason="Apple Silicon 8 GB RAM chỉ nên chạy SD 1.5 ở 512×512; SDXL sẽ gây swap SSD nặng.",
                style_note=_style_tip(style, "sd15"),
            )
        )
    else:  # cpu_only
        recs.append(
            ModelRecommendation(
                model_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
                display_name="Stable Diffusion 1.5 + LCM-LoRA (CPU thử nghiệm)",
                tier_fit="fallback",
                precision="fp32",
                resolution=[512, 512],
                steps=6,
                memory_flags=["enable_attention_slicing", "lcm_scheduler"],
                min_vram_gb=0.0,
                min_ram_gb=12.0,
                disk_gb=4.5,
                commercial_license="CreativeML Open RAIL-M (được phép dùng thương mại).",
                reason="Giảm xuống 4–8 bước bằng LCM để vẫn sinh được ảnh nháp trên CPU; chỉ nên dùng để kiểm luồng, không dùng cho sản xuất hàng loạt.",
                style_note=_style_tip(style, "sd15"),
            )
        )

    extra_warnings = list(hw.warnings)
    if ram and recs and ram < recs[0].min_ram_gb:
        extra_warnings.append(
            f"RAM hệ thống ({ram} GB) thấp hơn mức khuyến nghị ({recs[0].min_ram_gb} GB) cho {recs[0].display_name}."
        )
    if recs and hw.free_disk_gb < recs[0].disk_gb:
        extra_warnings.append(
            f"Dung lượng ổ trống ({hw.free_disk_gb} GB) có thể không đủ tải {recs[0].display_name} (~{recs[0].disk_gb} GB)."
        )

    return {
        "schema": "assetloom-hardware-recommendation-v1",
        "hardware": asdict(hw),
        "style": {
            "id": style,
            **SUPPORTED_STYLES[style],
        },
        "supported_styles": [
            {"id": sid, **meta} for sid, meta in SUPPORTED_STYLES.items()
        ],
        "tier": {
            "id": tier_id,
            "summary": tier_summary,
        },
        "recommendations": [asdict(r) for r in recs],
        "warnings": extra_warnings,
    }


def style_from_profile_id(project_id: str) -> str:
    low = project_id.lower()
    if "chibi" in low:
        return "chibi"
    if "pixel" in low:
        return "pixel_art"
    if "paint" in low or "svhk" in low:
        return "painterly"
    return "cel_shading"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Quét cấu hình PC thật và gợi ý model AI sinh ảnh cho game."
    )
    parser.add_argument(
        "--style",
        choices=sorted(SUPPORTED_STYLES.keys()),
        default="cel_shading",
        help="Phong cách mỹ thuật game cần sinh ảnh.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Xuất kết quả dạng JSON chuẩn.",
    )
    args = parser.parse_args(argv)
    hw = probe_hardware()
    report = recommend_models(hw, style=args.style)
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("=== AssetLoom Hardware & Model Advisor ===")
    print(f"Hệ điều hành : {hw.os_name} {hw.os_version} ({hw.arch})")
    print(f"CPU          : {hw.cpu_name} ({hw.cpu_cores} luồng)")
    print(f"RAM          : {hw.ram_gb if hw.ram_gb is not None else 'Không đọc được'} GB")
    print(f"Ổ đĩa trống  : {hw.free_disk_gb} GB")
    mem_label = "Unified Memory" if hw.is_unified_memory else "VRAM"
    print(
        f"GPU / Backend: {hw.gpu_name or 'Không phát hiện GPU rời'} "
        f"[{hw.backend.upper()}] ({hw.vram_gb if hw.vram_gb is not None else 'N/A'} GB {mem_label})"
    )
    print(f"Phân tầng    : {report['tier']['summary']}")
    print(f"Phong cách   : {report['style']['label']}")
    print("\n--- Gợi ý Model ---")
    for idx, rec in enumerate(report["recommendations"], 1):
        print(f"{idx}. [{rec['tier_fit'].upper()}] {rec['display_name']} ({rec['model_id']})")
        print(
            f"   Độ phân giải: {rec['resolution'][0]}x{rec['resolution'][1]} · "
            f"Precision: {rec['precision']} · Steps: {rec['steps']}"
        )
        print(f"   Cờ tối ưu   : {', '.join(rec['memory_flags']) or 'Không cần'}")
        print(f"   License     : {rec['commercial_license']}")
        print(f"   Lý do       : {rec['reason']}")
        print(f"   Gợi ý style : {rec['style_note']}")
    if report["warnings"]:
        print("\n--- Cảnh báo ---")
        for w in report["warnings"]:
            print(f"- {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
