"""Reconstrói um par a partir dos escores originais e exporta cada acerto e erro."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experimentos.comum.metricas import medir
from experimentos.p1_complementaridade_2019.analisar import (
    METADADOS, alinhar, comparar_erros, digest, escrever_csv, ler_modelo, ponto_operacional,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analise", required=True, type=Path)
    parser.add_argument("--modelo-a", required=True)
    parser.add_argument("--modelo-b", required=True)
    parser.add_argument("--saida", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.modelo_a == args.modelo_b:
        raise ValueError("Escolha dois modelos diferentes")
    origem, destino = args.analise.expanduser().resolve(), args.saida.expanduser().resolve()
    if not (origem / "concluido.json").is_file():
        raise ValueError("A análise de origem não terminou")
    manifesto = json.loads((origem / "manifesto.json").read_text(encoding="utf-8"))
    fontes = {m["modelo"]: m for m in manifesto["modelos"]}
    modelos = []
    for nome in (args.modelo_a, args.modelo_b):
        if nome not in fontes:
            raise ValueError(f"Modelo ausente do manifesto: {nome}")
        modelo = ler_modelo(nome, Path(fontes[nome]["pasta"]))
        if modelo["arquivos_sha256"] != fontes[nome]["sha256"]:
            raise ValueError(f"A origem mudou desde a análise: {nome}")
        modelos.append(modelo)
    ids, registros = alinhar(modelos)
    classes = np.array([r["rotulo"] == "spoof" for r in registros], dtype=np.int32)
    with (origem / "modelos.csv").open(encoding="utf-8-sig") as f:
        resumos = {r["modelo"]: r for r in csv.DictReader(f)}
    logits, predicoes, limiares = [], [], []
    for m in modelos:
        valores = np.array([m["registros"][i]["logit_spoof"] for i in ids])
        metricas = medir(classes, valores, m["config"]["asv_dev"]["taxas"])
        for campo in ("eer", "min_tdcf"):
            if not np.isclose(metricas[campo], float(resumos[m["nome"]][campo]), rtol=1e-10, atol=1e-12):
                raise ValueError("Métrica da tabela não corresponde aos escores originais")
        limiar, _, pred = ponto_operacional(classes, valores, m["config"]["asv_dev"]["taxas"])
        if limiar != float(resumos[m["nome"]]["limiar_cm_dev"]):
            raise ValueError("Limiar da tabela não corresponde aos escores originais")
        logits.append(valores)
        predicoes.append(pred)
        limiares.append(limiar)
    erros = [p != classes for p in predicoes]
    resumo = comparar_erros(*erros)
    # A tabela original pode ter a ordem A/B invertida.
    with (origem / "pares.csv").open(encoding="utf-8-sig") as f:
        pares = [r for r in csv.DictReader(f) if r["classe"] == "todos" and
                 {r["modelo_a"], r["modelo_b"]} == {args.modelo_a, args.modelo_b}]
    if len(pares) != 1:
        raise ValueError("Par ausente ou duplicado na tabela")
    erros_ordenados = erros if pares[0]["modelo_a"] == args.modelo_a else erros[::-1]
    esperado = comparar_erros(*erros_ordenados)
    for campo, valor in esperado.items():
        registrado = pares[0][campo]
        if valor is None:
            correto = registrado == ""
        else:
            correto = registrado != "" and np.isclose(float(registrado), valor, rtol=1e-10, atol=1e-12)
        if not correto:
            raise ValueError(f"Contagem inconsistente na tabela: {campo}")
    categorias = {
        (False, False): "ambos_acertam", (True, False): "a_erra_b_acerta",
        (False, True): "a_acerta_b_erra", (True, True): "ambos_erram",
    }
    casos = []
    for i, r in enumerate(registros):
        casos.append({**{k: r[k] for k in METADADOS}, "classe_real": int(classes[i]),
                      "logit_a": float(logits[0][i]), "logit_b": float(logits[1][i]),
                      "limiar_cm_a": limiares[0], "limiar_cm_b": limiares[1],
                      "pred_spoof_a": int(predicoes[0][i]), "pred_spoof_b": int(predicoes[1][i]),
                      "categoria": categorias[bool(erros[0][i]), bool(erros[1][i])]})
    destino.mkdir(parents=True, exist_ok=False)
    escrever_csv(destino / "casos.csv", casos)
    detalhes = {"modelo_a": args.modelo_a, "modelo_b": args.modelo_b, **resumo,
                "analise": str(origem), "manifesto_origem_sha256": digest(origem / "manifesto.json"),
                "interpretacao": "Diagnóstico dev com limiares de min t-DCF; não é desempenho de fusão."}
    (destino / "resumo.json").write_text(json.dumps(detalhes, indent=2, ensure_ascii=False), encoding="utf-8")
    (destino / "concluido.json").write_text(json.dumps({"audios": len(ids)}), encoding="utf-8")
    print(f"Par reconstruído dos escores originais. Casos: {len(ids)}. Resumo: {resumo}")


if __name__ == "__main__":
    main()
