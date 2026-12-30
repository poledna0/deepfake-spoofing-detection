"""Adaptador para o pacote Python v1 distribuído pelo ASVspoof 2019."""

import hashlib
import io
import types
from functools import lru_cache
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from experimentos.comum.caminhos import SAIDA
from preparacao_dados.dividir_condicoes import CONDICOES, grupo_acustico

URL = "https://www.asvspoof.org/asvspoof2019/tDCF_python_v1.zip"
SHA256 = "0e60f66ac297cf6bd49539af5e7650d799e1aedb7b50496450aa12d4eb4adbaa"
PACOTE = SAIDA / "tdcf2019.zip"
CUSTOS = {
    "Pspoof": 0.05, "Ptar": 0.95 * 0.99, "Pnon": 0.95 * 0.01,
    "Cmiss_asv": 1, "Cfa_asv": 10, "Cmiss_cm": 1, "Cfa_cm": 10,
}


@lru_cache(maxsize=1)
def oficial():
    if not PACOTE.exists():
        with urlopen(URL, timeout=45) as resposta:
            conteudo = resposta.read()
    else:
        conteudo = PACOTE.read_bytes()
    if hashlib.sha256(conteudo).hexdigest() != SHA256:
        raise ValueError("SHA-256 divergente no pacote oficial ASVspoof 2019")
    if not PACOTE.exists():
        PACOTE.parent.mkdir(exist_ok=True, parents=True)
        PACOTE.write_bytes(conteudo)
    # Carrega somente o módulo de métricas do arquivo verificado, sem extrair o pacote.
    with ZipFile(io.BytesIO(conteudo)) as pacote:
        codigo = pacote.read("tDCF_python_v1/eval_metrics.py")
    modulo = types.ModuleType("asvspoof2019_eval_metrics")
    exec(compile(codigo, "tDCF_python_v1/eval_metrics.py", "exec"), vars(modulo))
    return modulo


def taxas_asv(alvos, impostores, ataques):
    em = oficial()
    _, limiar = em.compute_eer(alvos, impostores)
    return tuple(map(float, em.obtain_asv_error_rates(alvos, impostores, ataques, limiar)))


def referencia_dev(pasta, grupo):
    """Fixa o ponto ASV do dev nos mesmos 18 códigos permitidos da rodada."""
    prefixo = "ASVspoof2019.PA.asv.dev.gi.trl"
    protocolo = pasta / f"{prefixo}.txt"
    escores = pasta / f"{prefixo}.scores.txt"
    arquivos = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (protocolo, escores)}
    if arquivos[protocolo.name] != "3424ee623bb9b5efffd73672af08ed78bc7dbaee318be01afa0af2d87d282c37":
        raise ValueError("Protocolo ASV dev diferente da versão conferida")
    if arquivos[escores.name] != "86c0d95952f4bf86e24ba7e5ebc64e6624dc31207355c145da53f3099950675a":
        raise ValueError("Escores ASV dev diferentes da versão conferida")
    grupos = {"target": [], "nontarget": [], "spoof": []}
    with protocolo.open() as linhas, escores.open() as valores:
        for linha, valor in zip(linhas, valores, strict=True):
            _, _, condicao, ataque, classe = linha.split()
            origem, alvo, escore = valor.split()
            if (ataque, classe) != (origem, alvo) or condicao not in CONDICOES or not np.isfinite(float(escore)):
                raise ValueError("Protocolo e escores ASV incompatíveis")
            if grupo_acustico(condicao) != grupo:
                grupos[classe].append(float(escore))
    quantidades = {chave: len(v) for chave, v in grupos.items()}
    if min(quantidades.values()) == 0:
        raise ValueError("Faltam tentativas ASV na rodada")
    taxas = taxas_asv(*(np.array(grupos[c]) for c in ("target", "nontarget", "spoof")))
    return {"sha256": arquivos, "quantidades": quantidades, "taxas": taxas}


def main():
    oficial()
    print(f"Pacote ASVspoof 2019 verificado em {PACOTE}")


if __name__ == "__main__":
    main()
