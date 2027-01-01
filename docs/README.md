# ASVspoof PA · guia de estudo e execução

**Pesquisa: MODELAGEM DE REPRESENTAÇÕES LATENTES PARA DETECÇÃO DE ATAQUES DE AUDIO SPOOFING.**

Para construir a base do zero e saber o que estudar em sequência, siga o [plano de estudos](19-plano-de-estudos.md). Ele organiza matemática, programação, áudio, representações latentes, treinamento, avaliação, ensembles, atenção e MoE, com exercícios e perguntas de revisão.

**Uma gravação da voz certa pode enganar um sistema de reconhecimento de locutor?** Nosso projeto investiga se um detector consegue reconhecer a reprodução de uma gravação mesmo quando mudam a sala, o microfone e o aparelho de reprodução.

Para apresentar o andamento, siga a [linha do tempo](12-linha-do-tempo.md). A preparação, as duas rodadas iniciais e a generalização em 2019 têm resultados conferidos. A [consulta de 01/01](20-acompanhamento-2027-01-01.md) e a [complementaridade dos erros](16-complementaridade-dos-erros.md) distinguem o que já foi medido dos controles pendentes. O [guia de reprodução dos números](17-como-reproduzir-cada-numero.md) detalha cada decisão e contagem.

## O que o orientador pediu e onde entra a nossa ideia

O [plano de P1 a P4](07-plano-experimental.md) organiza a pesquisa em torno da transferência entre condições acústicas e bases. Começaremos com modelos individuais, passaremos a grupos de 3, 5, 7 e 9 especialistas e compararemos formas de combinar as decisões. O PA 2021 é o teste externo. O acesso ao PA Real 2019 já foi solicitado e aguarda liberação.

A [representação híbrida](06-modelos-e-metricas.md#representação-híbrida) é a ideia adicional aprovada para investigação em P1. O ramo de forma de onda e o ramo de Log-Mel descrevem o mesmo trecho. A autoatenção pode relacionar momentos distintos desse trecho. O gate de P4 resolve outra pergunta: quanto peso dar a cada especialista para um áudio novo?

## Por onde começar

| O que você quer fazer? | Onde começar | O que você deve conseguir explicar |
| --- | --- | --- |
| Entender a pesquisa do zero | [01 · Fundamentos](01-fundamentos.md) | Como um replay chega ao microfone e o que o detector decide. |
| Mostrar um exemplo ao orientador | [02 · Sete mapas do mesmo áudio](02-espectrogramas.md) | Qual informação cada representação preserva ou perde. |
| Reproduzir a geração | [03 · Conversor](03-conversao.md) | Como configurar uma máquina, processar um FLAC e retomar um lote. |
| Entender os números da base | [04 · Catálogos e protocolos](04-catalogos.md) | Como uma linha do protocolo vira um exemplo rotulado e por que há arquivos extras. |
| Levar os dados para a GPU | [05 · Transferência e TensorFlow](05-tensorflow.md) | Como localizar as matrizes, verificar o primeiro lote e interpretar suas dimensões. |
| Aprender sobre as redes | [06 · Modelos e métricas](06-modelos-e-metricas.md) | Como treinar, combinar especialistas e medir os dois tipos de erro. |
| Organizar os experimentos | [07 · Plano experimental](07-plano-experimental.md) | O que já foi feito, quais comparações respondem às quatro perguntas e o que falta decidir. |
| Discutir os artigos | [08 · Literatura](08-literatura.md) | Como distinguir resultados publicados de hipóteses do projeto. |
| Ensaiar a apresentação | [09 · Roteiro e perguntas](09-apresentacao.md) | Como contar a pesquisa em cinco minutos e responder às perguntas da banca. |
| Rodar a P1 | [10 · Treino com GPU compartilhada](10-treino-p1.md) | Como conferir os sete tipos de NPZ, limitar a memória da GPU e comparar uma ResNet50 por representação. |
| Apresentar os resultados medidos | [11 · Resultados do piloto](11-resultados-piloto.md) | O que mudou na CQT, como o checkpoint foi escolhido e quais conclusões ainda dependem dos testes reservados. |
| Seguir a sequência da pesquisa | [12 · Linha do tempo](12-linha-do-tempo.md) | Por que cada etapa foi feita e o que seus resultados permitem concluir. |
| Testar as condições reservadas | [13 · Generalização em 2019](13-generalizacao-2019.md) | Avaliar os sete modelos congelados com condições vistas e inéditas. |
| Comparar arquiteturas e critérios | [14 · Arquiteturas e seleção dupla](14-arquiteturas-e-selecao-dupla.md) | Testar EfficientNet-B0 e preservar os melhores checkpoints por min t-DCF e EER. |
| Acompanhar os resultados parciais | [15 · Arquiteturas e canais](15-resultados-parciais-2019.md) | Distinguir resultados concluídos, controles pendentes e limitações das conclusões. |
| Investigar a diversidade dos modelos | [16 · Complementaridade dos erros](16-complementaridade-dos-erros.md) | Identificar erros comuns e exclusivos sem confundir um limite ideal com resultado de ensemble. |
| Reproduzir uma afirmação numérica | [17 · Da gravação à contagem](17-como-reproduzir-cada-numero.md) | Reconstruir decisões, conferir os 276 exemplos e entender quais arquivos sustentam cada conta. |
| Preparar duas vistas no mesmo modelo | [18 · CQT + multitaper](18-multiview-cqt-multitaper.md) | Entender concatenação, cross-attention, pareamento e controles antes de treinar. |
| Construir a base teórica em sequência | [19 · Plano de estudos](19-plano-de-estudos.md) | Seguir as etapas, praticar exercícios e conferir o entendimento de cada conceito da pesquisa. |
| Consultar a situação conferida em 01/01 | [20 · Andamento dos treinos](20-acompanhamento-2027-01-01.md) | Distinguir os 38 treinos concluídos, os quatro pendentes e a comparação de canais já completa. |

**Primeira leitura:** para formação de base, siga a sequência do capítulo 19. Para uma visita rápida ao projeto, estude 01 e 02 com as imagens abertas, siga uma gravação pelo capítulo 04, leia 06 e 07 e ensaie o capítulo 09. Os capítulos 03 e 05 servem de referência na hora de executar o código.

## O que já posso mostrar?

| Evidência | Onde conferir |
| --- | --- |
| Sete representações de uma tentativa real de replay | [Galeria explicada](02-espectrogramas.md) |
| 1.161.540 tentativas rotuladas e 22.626 FLACs fora dos protocolos CM utilizados | [Conferência por partição](07-plano-experimental.md) |
| 27 combinações acústicas presentes nas três partições de 2019 e nove tipos de replay em cada uma | [Exemplo de contagem de ataques](04-catalogos.md) |
| Diferença entre um resultado medido e uma proposta de divisão | [Exemplo de protocolo com nove códigos reservados](07-plano-experimental.md#como-separar-condições-antes-do-treino) |

Você consegue apresentar esses pontos usando o repositório sem acesso ao servidor. Para repetir a contagem, use os CSVs locais. Para treinar, será preciso disponibilizar também as matrizes correspondentes na máquina de treino.

## O percurso de uma gravação

```mermaid
flowchart TD
    A[FLAC com a gravação] --> B[Conversor: sete mapas NPZ]
    A --> C[Identificador do arquivo]
    P[Protocolo CM oficial] --> D[Catálogo CSV por partição]
    C --> D
    B -->|Caminhos conferidos| D
    D --> E[Análise de condições, ataques e locutores]
    D --> F[Leitura de um tipo de NPZ por lote]
    F --> G[ResNet50 com os sete mapas]
    G -.-> H[Escores por áudio e EER por condição]
```

O carregador e a primeira rodada dos sete mapas já foram executados no servidor de treino. O exemplo de uma gravação aparece nos capítulos 04 e 05 para que você consiga conferir o caminho no próprio CSV.

## Onde está cada parte do código

| Arquivos | Responsabilidade |
| --- | --- |
| [gerar.py](../espectrogramas/gerar.py) e [config.txt](../espectrogramas/config.txt) | Montar as tarefas que cada máquina executa. |
| [main.py](../espectrogramas/main.py) e [caminhos.py](../espectrogramas/caminhos.py) | Ler o FLAC, preservar a partição e gravar os arquivos. |
| [representacoes.py](../espectrogramas/representacoes.py) | Calcular os sete mapas. |
| [catalogo_pa.py](../espectrogramas/catalogo_pa.py) | Conferência específica de 2021 e catálogo auxiliar. |
| [gerar_catalogos.py](../preparacao_dados/gerar_catalogos.py) e [config.txt](../preparacao_dados/config.txt) | Produzir os quatro CSVs usados nos experimentos. |
| [analisar_condicoes.py](../preparacao_dados/analisar_condicoes.py) | Contar classes e ataques por condição e comparar identificadores. |
| [carregamento.py](../preparacao_dados/carregamento.py) | Ler os NPZs em lotes para o TensorFlow. |

Execute os comandos dos guias na raiz do repositório, salvo indicação em contrário. Os arquivos de configuração ficam junto aos programas que os leem. Os catálogos e as matrizes ficam fora do Git. Para recuperar só as contagens, basta ter os três catálogos de 2019 e seguir o [capítulo 04](04-catalogos.md).
