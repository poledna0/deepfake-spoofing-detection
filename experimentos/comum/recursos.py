"""Seleção da GPU, cota de memória e pausas compartilhadas."""

import subprocess
import numpy as np

from experimentos.comum.caminhos import RAIZ_PROJETO


def ler_gpu(secao):
    """Uma interpretação das mesmas opções para treino, inferência e fila."""
    indice = int(secao.get("indice", -1))
    memoria = float(secao.get("memoria_gib", 0)) * 1024
    ativo = int(secao.get("tempo_ativo_pct", 100))
    pausa = int(secao.get("pausa_ms", 0))
    if indice < 0 or not np.isfinite(memoria) or memoria < 1 or pausa < 0 or not 1 <= ativo <= 100:
        raise ValueError("Em [gpu], informe indice >= 0, memoria_gib positiva, tempo_ativo_pct de 1 a 100 e pausa_ms >= 0")
    return {"gpu": indice, "memoria_gpu_mib": int(memoria), "tempo_ativo_pct": ativo, "pausa_ms": pausa}


def configurar_gpu(config, indice, memoria):
    if indice is None:
        config.set_visible_devices([], "GPU")
        return []
    gpus = config.list_physical_devices("GPU")
    if indice >= len(gpus):
        raise RuntimeError(f"GPU {indice} indisponível. Dispositivos visíveis: {gpus}")
    gpu = gpus[indice]
    config.set_visible_devices([gpu], "GPU")
    config.set_logical_device_configuration(gpu, [config.LogicalDeviceConfiguration(memory_limit=memoria)])
    print(f"GPU {gpu.name} | teto de alocação do TensorFlow {memoria} MiB", flush=True)
    return [gpu]


def pausa_lote(segundos, tempo_ativo_pct, pausa_ms):
    """Alterna tempo de trabalho e descanso do processo, respeitando a pausa mínima."""
    return max(pausa_ms / 1000, segundos * (100 - tempo_ativo_pct) / tempo_ativo_pct)


def versao_codigo():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=RAIZ_PROJETO,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
