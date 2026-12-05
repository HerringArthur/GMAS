"""Resolve allocated CUDA devices to disjoint NVLink pairs before assigning ranks."""

import ctypes
import re
import subprocess
import uuid


def cuda_uuid(ordinal=0):
    # Ray and Slurm can both remap CUDA ordinals. Ask the CUDA driver about
    # the process-visible device, and join on UUID, never on the CUDA ordinal.
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    for function, args in (
        (driver.cuInit, (0,)),
        (driver.cuDeviceGet, (ctypes.byref(device), ordinal)),
        (driver.cuDeviceGetUuid, (ctypes.byref(raw), device)),
    ):
        if function(*args) != 0:
            raise RuntimeError(f"{function.__name__} failed while resolving CUDA device {ordinal}")
    return "GPU-" + str(uuid.UUID(bytes=bytes(raw)))


def nvlink_peers(device_uuid, inventory, topology):
    devices = {}
    for line in inventory.strip().splitlines():
        index, gpu_uuid = (field.strip() for field in line.split(","))
        devices[f"GPU{int(index)}"] = gpu_uuid
    rows = [line.split() for line in topology.splitlines() if line.strip()]
    columns = [label for label in rows[0] if re.fullmatch(r"GPU\d+", label)] if rows else []
    for row in rows[1:]:
        if devices.get(row[0]) == device_uuid and len(row) > len(columns) and columns:
            return [devices[label] for label, link in zip(columns, row[1:]) if re.fullmatch(r"NV[1-9]\d*", link)]
    raise ValueError(f"GPU {device_uuid} is missing from nvidia-smi topology")


def probe_nvlink():
    """Runs once in each one-GPU Ray placement bundle, before model startup."""
    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15)

    try:
        gpu = cuda_uuid()
        peers = nvlink_peers(gpu, smi("--query-gpu=index,uuid", "--format=csv,noheader"), smi("topo", "-m"))
        return gpu, peers, None
    except (OSError, AttributeError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return None, [], str(exc)


def paired_bundle_order(reports):
    """Return bundle indices with verified partners adjacent, or explain the fallback."""
    by_uuid = {}
    for index, (gpu, _, error) in enumerate(reports):
        if error:
            raise ValueError(f"bundle {index}: {error}")
        if gpu in by_uuid:
            raise ValueError(f"duplicate allocated GPU {gpu}")
        by_uuid[gpu] = index

    pairs = []
    for index, (gpu, peers, _) in enumerate(reports):
        partners = set(peers).intersection(by_uuid) - {gpu}
        if len(partners) != 1:
            raise ValueError(f"{gpu} has {len(partners)} allocated NVLink partners, expected one")
        partner = by_uuid[partners.pop()]
        if gpu not in reports[partner][1]:
            raise ValueError(f"asymmetric NVLink topology for {gpu}")
        if index < partner:
            pairs.append((index, partner))
    return [index for pair in pairs for index in pair]
