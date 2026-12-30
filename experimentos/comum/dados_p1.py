"""Conferência dos espectrogramas do acervo e preparação da rodada piloto de STFT."""

import csv
import json
import random
import re
from pathlib import PurePosixPath

from tqdm import tqdm

from preparacao_dados.analisar_condicoes import analisar
from preparacao_dados.dividir_condicoes import CONDICOES, grupo_acustico
from preparacao_dados.gerar_catalogos import PARTICOES, ler_configuracao, ler_npz, resolver


def registros_acervo(pasta, raiz, nome, tipos):
    """Lê um CSV por vez e inclui os mapas de FLACs fora do protocolo CM."""
    base, parte = PARTICOES[nome]
    prefixo = f"{base}/ASVspoof{nome[-4:]}_PA_{parte}/flac"
    resumo = json.loads((pasta / f"{nome}_resumo.json").read_text(encoding="utf-8"))
    if resumo["falhas"] or (resumo["base"], resumo["particao"]) != (base, parte):
        raise ValueError(f"Confira o resumo de {nome} antes de validar os mapas")
    extras = resumo["flacs_sem_protocolo"]
    ids = set()
    with (pasta / f"{nome}.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            identificador = linha["id"]
            if not identificador or identificador in ids:
                raise ValueError(f"{nome}: ID vazio ou duplicado {identificador}")
            ids.add(identificador)
            for tipo in tipos:
                caminho = PurePosixPath(linha[tipo])
                if (not linha[tipo].startswith(f"{tipo}/{prefixo}/") or ".." in caminho.parts
                        or "\\" in linha[tipo] or ":" in linha[tipo] or caminho.name != f"{identificador}.npz"):
                    raise ValueError(f"{nome}: caminho inválido para {tipo} de {identificador}")
            yield linha
    if len(ids) != resumo["linhas_protocolo"]:
        raise ValueError(f"{nome}: contagem do CSV difere do resumo")
    if not extras:
        return

    # O pacote transferido pode conter só os CSVs e os resumos.
    lista = pasta / f"{nome}_sem_protocolo.txt"
    if lista.exists():
        adicionais = {id_ + ".npz" for id_ in lista.read_text(encoding="utf-8-sig").splitlines()}
    else:
        adicionais = set()
        for tipo in tipos:
            diretorio = raiz / tipo / prefixo
            adicionais.update(p.relative_to(diretorio).as_posix() for p in diretorio.rglob("*.npz")
                              if p.stem not in ids)
            if len(adicionais) >= extras:
                break
    if len(adicionais) != extras:
        raise ValueError(f"{nome}: {len(adicionais)} de {extras} extras identificados. "
                         f"Copie {lista.name} do servidor de origem para {pasta} e repita a conferência.")
    for relativo in sorted(adicionais):
        audio = PurePosixPath(relativo)
        if (audio.is_absolute() or ".." in audio.parts or ":" in relativo or "\\" in relativo
                or audio.stem in ids or not re.fullmatch(r"PA_[TDE]_[0-9]+", audio.stem)):
            raise ValueError(f"{nome}: caminho extra inválido {relativo}")
        yield {"id": audio.stem, **{tipo: f"{tipo}/{prefixo}/{relativo}" for tipo in tipos}}


def conferir_npz(raiz, dados, relatorio, tipos=("stft",)):
    """Percorre toda a rodada e guarda cada falha, mesmo após encontrar um arquivo ruim."""
    if not raiz.is_dir():
        raise FileNotFoundError(f"Confira a raiz dos espectrogramas: {raiz}")
    relatorio.parent.mkdir(parents=True, exist_ok=True)
    falhas = constantes = total = 0
    with relatorio.open("x", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["particao", "id", "tipo", "caminho", "situacao", "detalhe"])
        for parte, registros in dados.items():
            for r in tqdm(registros, desc=parte, unit="áudio"):
                for tipo in tipos:
                    total += 1
                    try:
                        matriz = ler_npz(raiz / r[tipo], tipo, (224, 224))
                    except ValueError as erro:
                        falhas += 1
                        escritor.writerow([parte, r["id"], tipo, r[tipo], "falha", str(erro)])
                        continue
                    minimo = matriz.min()
                    if minimo == matriz.max():
                        constantes += 1
                        escritor.writerow([parte, r["id"], tipo, r[tipo], "aviso", f"valor constante {minimo}"])
    print(f"{total} arquivos conferidos | {falhas} falhas | {constantes} constantes | {relatorio}")
    if falhas:
        raise ValueError("Confira os arquivos com falha no relatório antes do treino")


def caminhos_npz(config):
    geral = ler_configuracao(config)["geral"]
    tamanho = tuple(map(int, geral.get("tamanho", "224 224").split()))
    if geral.get("formato", "npz") != "npz" or tamanho != (224, 224):
        raise ValueError("Esta operação requer mapas em NPZ de 224 × 224")
    raiz = resolver(geral["espectrogramas"], config)
    return raiz, resolver(geral["saida"], config)


def ler_rodada(config, grupo, teste_rapido=False, semente=42, tipos=("stft",), lote=8):
    raiz, pasta = caminhos_npz(config)
    pasta = pasta / "p1" / f"grupo_{grupo}"
    esperadas = {c for c in CONDICOES if grupo_acustico(c) != grupo}
    dados = {}
    locutores_treino = set()
    ids_treino = set()
    for parte, prefixo in (("train", "T"), ("dev", "D")):
        caminho = pasta / f"{parte}_2019.csv"
        resumo, ids, locutores = analisar(caminho, parte)
        contagens = (200, 1800) if parte == "train" else (200, 900)
        if {r[1] for r in resumo} != esperadas or any(r[2:4] != contagens for r in resumo):
            raise ValueError(f"{caminho}: condições ou contagens incompatíveis com a rodada piloto")
        if parte == "train":
            ids_treino, locutores_treino = ids, locutores
        elif ids & ids_treino or locutores & locutores_treino:
            raise ValueError("Gravações ou locutores compartilhados entre treino e desenvolvimento")

        registros = []
        with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
            for linha in csv.DictReader(arquivo):
                identificador = linha["id"]
                audio = PurePosixPath(linha["flac"])
                if (audio.is_absolute() or ".." in audio.parts or "\\" in linha["flac"]
                        or ":" in linha["flac"] or audio.name != f"{identificador}.flac"):
                    raise ValueError(f"{caminho}: caminho FLAC incompatível com {identificador}")
                if not re.fullmatch(f"PA_{prefixo}_[0-9]+", identificador):
                    raise ValueError(f"{caminho}: ID incompatível com {parte}: {identificador}")
                for tipo in tipos:
                    esperado = f"{tipo}/2019-pa/ASVspoof2019_PA_{parte}/flac/{audio.with_suffix('.npz')}"
                    if linha[tipo] != esperado:
                        raise ValueError(f"{caminho}: caminho {tipo} incompatível com {identificador}")
                registro = {chave: linha[chave] for chave in
                            ("id", *tipos, "locutor", "rotulo", "condicao_acustica", "ataque")}
                registro["classe"] = int(linha["classe"])
                registros.append(registro)

        if teste_rapido:
            sorteio = random.Random(semente)
            registros = [r for classe in (0, 1) for r in
                         sorteio.sample([r for r in registros if r["classe"] == classe], max(8, (lote + 1) // 2))]
        dados[parte] = registros
        genuinos = sum(r["classe"] == 0 for r in registros)
        print(f"{parte}: {len(registros)} áudios ({genuinos} genuínos, {len(registros)-genuinos} replays)")
    return raiz, pasta, dados
