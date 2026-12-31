"""Compara erros de checkpoints completos usando somente escores do dev de 2019."""

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from experimentos.comum.avaliador_2019 import CUSTOS, oficial
from experimentos.comum.metricas import medir
from experimentos.comum.recursos import versao_codigo
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver

METADADOS = ("base", "particao", "id", "locutor", "rotulo", "condicao_acustica", "ataque")


def digest(caminho):
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def ler_modelo(nome, pasta):
    arquivos = {n: digest(pasta / n) for n in ("config.json", "melhor.json", "escores_dev.csv")}
    config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    melhor = json.loads((pasta / "melhor.json").read_text(encoding="utf-8"))
    if config.get("teste_rapido") or config["grupo"] not in (0, 1, 2):
        raise ValueError(f"{nome}: configure um treino completo de um grupo válido")
    if config.get("criterio", "eer") != melhor.get("criterio_selecao", "eer"):
        raise ValueError(f"{nome}: critério do checkpoint difere do protocolo")
    if any(not re.fullmatch(r"[0-9a-f]{64}", config["sha256"][p]) for p in ("train", "dev")):
        raise ValueError(f"{nome}: hashes dos catálogos inválidos")
    taxas = np.asarray(config["asv_dev"]["taxas"], dtype=float)
    if taxas.shape != (3,) or not np.isfinite(taxas).all() or np.any((taxas < 0) | (taxas > 1)):
        raise ValueError(f"{nome}: referência ASV inválida")
    registros = {}
    with (pasta / "escores_dev.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        for r in csv.DictReader(arquivo):
            id_ = r["id"]
            if id_ in registros or not re.fullmatch(r"PA_D_[0-9]+", id_):
                raise ValueError(f"{nome}: ID de desenvolvimento inválido ou duplicado")
            if (r["base"], r["particao"]) != ("2019-pa", "dev") or r["rotulo"] not in ("bonafide", "spoof"):
                raise ValueError(f"{nome}: use somente desenvolvimento CM do PA 2019")
            valor = float(r["logit_spoof"])
            if not np.isfinite(valor) or float(r["escore_cm"]) != -valor:
                raise ValueError(f"{nome}: escore inválido ou sentido incompatível")
            registros[id_] = {k: r[k] for k in METADADOS} | {"logit_spoof": valor}
    if len(registros) != config["quantidades"]["dev"]:
        raise ValueError(f"{nome}: contagem difere do treino")
    if len({r["rotulo"] for r in registros.values()}) != 2:
        raise ValueError(f"{nome}: faltam classes")
    return {"nome": nome, "pasta": pasta, "config": config, "melhor": melhor,
            "arquivos_sha256": arquivos, "registros": registros}


def alinhar(modelos):
    referencia = modelos[0]
    ids = sorted(referencia["registros"])
    for m in modelos[1:]:
        if (m["config"]["grupo"], m["config"]["sha256"], m["config"]["asv_dev"]) != (
                referencia["config"]["grupo"], referencia["config"]["sha256"], referencia["config"]["asv_dev"]):
            raise ValueError("Use o mesmo grupo, catálogos e referência ASV nos modelos")
        if set(m["registros"]) != set(ids):
            raise ValueError("IDs diferentes entre modelos")
        for id_ in ids:
            if any(m["registros"][id_][c] != referencia["registros"][id_][c] for c in METADADOS):
                raise ValueError(f"Metadados divergentes para {id_}")
    return ids, [referencia["registros"][i] for i in ids]


def ponto_operacional(classes, logits, taxas):
    """Escolhe um limiar dev de menor t-DCF que possa ser aplicado sem dividir empates."""
    cm = -np.asarray(logits, dtype=float)
    curva, limiares = oficial().compute_tDCF(cm[classes == 0], cm[classes == 1], *taxas, CUSTOS, False)
    limiares = limiares.copy()
    limiares[0] = np.nextafter(cm.min(), -np.inf)
    # O avaliador inclui pontos intermediários entre escores empatados. Um limiar
    # real precisa tratar todos os escores iguais da mesma maneira.
    aplicaveis = np.r_[limiares[:-1] < limiares[1:], True] & np.isfinite(limiares)
    indices = np.flatnonzero(aplicaveis)
    indice = indices[np.argmin(curva[indices])]
    limiar = float(limiares[indice])
    # Genuíno somente acima do limiar; escore igual ao limiar é rejeitado.
    return limiar, float(curva[indice]), (cm <= limiar).astype(np.int32)


def contagens(classes, predicoes):
    genuinos, ataques = classes == 0, classes == 1
    fr = int(np.sum(predicoes[genuinos] == 1))
    fa = int(np.sum(predicoes[ataques] == 0))
    ng, na = int(genuinos.sum()), int(ataques.sum())
    return {"audios": len(classes), "bonafide": ng, "spoof": na,
            "rejeicoes_genuinos": fr, "replays_aceitos": fa, "erros": fr + fa,
            "taxa_rejeicao_genuinos": fr / ng if ng else None,
            "taxa_aceitacao_replay": fa / na if na else None}


def comparar_erros(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    comuns, uniao = int(np.sum(a & b)), int(np.sum(a | b))
    return {"audios": len(a), "erros_a": int(a.sum()), "erros_b": int(b.sum()),
            "erros_ambos": comuns, "erros_so_a": int(np.sum(a & ~b)),
            "erros_so_b": int(np.sum(b & ~a)), "ambos_corretos": int(np.sum(~a & ~b)),
            "jaccard_erros": comuns / uniao if uniao else None,
            "ganho_oraculo_sobre_melhor": int(min(a.sum(), b.sum())) - comuns}


def escrever_csv(caminho, linhas):
    with caminho.open("w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def main(argv=None):
    inicio = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--saida", required=True, type=Path)
    args = parser.parse_args(argv)
    config, saida = args.config.expanduser().resolve(), args.saida.expanduser().resolve()
    config_bytes = config.read_bytes()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    secao = ler_configuracao(config)["modelos"]
    if len(secao) < 2 or any(not re.fullmatch(r"[a-z0-9_]+", n) for n in secao):
        raise ValueError("Declare pelo menos dois modelos com nomes simples e únicos")
    modelos = [ler_modelo(n, resolver(p, config)) for n, p in secao.items()]
    if len({m["pasta"] for m in modelos}) != len(modelos):
        raise ValueError("Uma pasta de modelo foi indicada mais de uma vez")
    ids, registros = alinhar(modelos)
    classes = np.array([r["rotulo"] == "spoof" for r in registros], dtype=np.int32)
    condicoes = np.array([r["condicao_acustica"] for r in registros])
    taxas = modelos[0]["config"]["asv_dev"]["taxas"]
    resumos, por_condicao, pares, previsoes = [], [], [], {}
    for m in modelos:
        logits = np.array([m["registros"][i]["logit_spoof"] for i in ids])
        metricas = medir(classes, logits, taxas)
        for c in ("eer", "min_tdcf"):
            if not np.isclose(metricas[c], m["melhor"][c], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Métricas não reproduzidas para {m['nome']}")
        limiar, custo, predicoes = ponto_operacional(classes, logits, taxas)
        previsoes[m["nome"]] = predicoes
        resumos.append({"modelo": m["nome"], **metricas, "limiar_cm_dev": limiar,
                        "tdcf_limiar_aplicavel": custo, **contagens(classes, predicoes)})
        for condicao in sorted(set(condicoes)):
            mascara = condicoes == condicao
            por_condicao.append({"modelo": m["nome"], "condicao": condicao,
                                 **contagens(classes[mascara], predicoes[mascara])})
    for a, b in combinations(previsoes, 2):
        erros_a, erros_b = previsoes[a] != classes, previsoes[b] != classes
        for classe, mascara in (("todos", np.ones(len(classes), dtype=bool)),
                                 ("bonafide", classes == 0), ("spoof", classes == 1)):
            pares.append({"modelo_a": a, "modelo_b": b, "classe": classe,
                          **comparar_erros(erros_a[mascara], erros_b[mascara])})
    saida.mkdir(parents=True, exist_ok=False)
    escrever_csv(saida / "modelos.csv", resumos)
    escrever_csv(saida / "condicoes.csv", por_condicao)
    escrever_csv(saida / "pares.csv", pares)
    escrever_csv(saida / "predicoes_dev.csv", [{**{k: r[k] for k in METADADOS},
                   **{f"pred_spoof_{n}": int(v[i]) for n, v in previsoes.items()}} for i, r in enumerate(registros)])
    fontes = []
    for m in modelos:
        if any(digest(m["pasta"] / n) != h for n, h in m["arquivos_sha256"].items()):
            raise ValueError("Arquivos de origem mudaram durante a análise; descarte a saída incompleta")
        fontes.append({"modelo": m["nome"], "pasta": str(m["pasta"]),
                       "sha256": m["arquivos_sha256"], "commit_treino": m["config"].get("commit")})
    if digest(config) != config_hash:
        raise ValueError("A configuração mudou durante a análise")
    (saida / "config-origem.txt").write_bytes(config_bytes)
    manifesto = {"inicio_analise_utc": inicio, "fim_analise_utc": datetime.now(timezone.utc).isoformat(),
                 "commit_analise": versao_codigo(), "config_sha256": config_hash,
                 "grupo": modelos[0]["config"]["grupo"], "particao": "dev_2019",
                 "selecao_limiar": "min_tdcf_dev_sem_dividir_empates", "modelos": fontes,
                 "interpretacao": "Diagnóstico no desenvolvimento; oráculo usa rótulos e não é um ensemble."}
    (saida / "manifesto.json").write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    (saida / "concluido.json").write_text(json.dumps({"modelos": len(modelos), "audios": len(ids)}), encoding="utf-8")
    print(f"Análise concluída para {len(modelos)} modelos e {len(ids)} gravações. Saída: {saida}")


if __name__ == "__main__":
    main()
