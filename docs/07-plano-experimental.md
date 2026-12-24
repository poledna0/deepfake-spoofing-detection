# Plano experimental de detecção de replay

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

O objetivo é descobrir se modelos especializados em ambientes acústicos diferentes conseguem detectar replay em condições desconhecidas. O estudo seguirá as quatro perguntas do orientador, com uma comparação adicional de representações complementares do áudio (multiview).

## Etapa atual — preparação dos dados

**Como ler este plano.** Os itens marcados e as contagens descrevem execuções realizadas. P1 a P4 descrevem o que queremos medir. O roteiro de treino ainda depende da escolha das condições reservadas e da validação do carregador na máquina de treino. [Resumo dos modelos e das métricas](06-modelos-e-metricas.md)

- [x] Implementar sete representações e publicar o conversor na `main`.
- [ ] Obter a extensão PA Real 2019 e conferir seus arquivos e protocolos separadamente.
- [x] Criar os catálogos (CSV) com uma linha por registro CM, identificador, caminho do FLAC, rótulo, locutor, partição, condição acústica, informação de ataque quando disponível e caminhos dos espectrogramas.
- [x] Conferir as classes por condição no PA 2019 e verificar os arquivos dos registros CM disponíveis.
- [x] Gerar os sete tipos para todas as quatro partições disponíveis no servidor (8.289.162 representações, sem falhas na geração).
- [x] Executar os catálogos no servidor e conferir correspondência com os protocolos, existência dos sete espectrogramas de cada registro CM e integridade de uma amostra de matrizes por partição. Veja o [guia dos catálogos](04-catalogos.md).
- [x] Compactar os espectrogramas e os catálogos para transferência.
- [ ] Definir, com os catálogos de 2019, quais condições acústicas serão vistas no treino e quais ficarão reservadas para teste.
- [ ] Transferir os pacotes para o servidor com GPU, conferir os arquivos e ajustar os caminhos no `config.txt` da preparação dos dados.
- [ ] Testar o carregamento de um lote de STFT do treino de 2019 no TensorFlow.

Os quatro catálogos foram gerados com sucesso no servidor capvaresca. A cópia local teve o SHA-256 do pacote conferido contra o servidor. Os resumos JSON e os CSVs estão em `preparacao_dados/saida/` na máquina de análise. O passo de transferência em aberto refere-se à máquina de treino.

| Partição | Registros CM | FLACs sem registro CM |
| --- | ---: | ---: |
| PA 2019 Train | 54.000 | 0 |
| PA 2019 Dev | 29.700 | 3.834 |
| PA 2019 Eval | 134.730 | 18.792 |
| PA 2021 Eval | 943.110 | 0 |
| **Total** | **1.161.540** | **22.626** |

Durante a geração, o conversor percorreu **1.184.166 FLACs** e produziu **8.289.162 mapas**. A diferença de 22.626 gravações vem dos arquivos sem linha CM nas duas partições indicadas. Para reproduzir o cálculo com o catálogo, multiplique 1.161.540 registros por sete caminhos. O resultado é **8.130.780 mapas vinculados aos protocolos**. Cada áudio aparece em apenas uma linha do seu CSV.

Os FLACs sem registro CM foram listados separadamente. Os modelos usarão os registros rotulados pelos protocolos oficiais. A base PA Real 2019 ainda está pendente.

### Distribuição por condição no PA 2019

A [análise dos catálogos](04-catalogos.md#como-conferir-as-condições-de-2019-em-outra-máquina) encontrou os mesmos 27 códigos acústicos em treino, desenvolvimento e avaliação. Cada código tem as contagens abaixo. Os três pares de partições apresentaram zero IDs de gravação e zero IDs de locutor em comum.

| Partição | Genuínos por condição | Replays por condição | Locutores por condição |
| --- | ---: | ---: | ---: |
| Train | 200 | 1.800 | 20 |
| Dev | 200 | 900 | 20 |
| Eval | 670 | 4.320 | 67 |

No treino, um classificador que sempre responde `spoof` acertaria 90% das gravações e erraria todas as genuínas. Por isso vamos comparar os modelos por EER. Os nove códigos de ataque aparecem em todas as condições, mas no treino há de 12 a 440 exemplos por combinação de condição e ataque. Ao comparar especialistas, vamos registrar também essa distribuição.

Para testar combinações acústicas inéditas, precisamos excluir os códigos reservados do treino e da seleção de hiperparâmetros. A divisão oficial por si só repete os 27 códigos entre partições.

O PA 2019 simulado é necessário para estudar a transferência proposta pelo orientador. Seus códigos acústicos representam combinações de tamanho de sala, reverberação e distância. Eles devem ser interpretados conforme o protocolo oficial. A equivalência entre uma condição e uma sala física, assim como os níveis de dificuldade, depende dos metadados disponíveis. [Plano PA 2019](https://datashare.ed.ac.uk/bitstream/handle/10283/3336/asvspoof2019_evaluation_plan.pdf?sequence=1) · [Metadados PA 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

O treino e a seleção de modelos usarão o PA 2019 simulado. O PA Real 2019 e o PA 2021 servirão como avaliações externas. O PA 2021 fica reservado até o protocolo e as configurações estarem definidos, sem influenciar decisões de treino, seleção dos especialistas ou pesos de fusão. [Plano PA 2021](https://www.asvspoof.org/asvspoof2021/asvspoof2021_evaluation_plan.pdf#page=3)

## P1 — melhor modelo individual

**Pergunta:** qual combinação de rede e representação tem menor erro em condições reservadas e quanto ela varia quando mudamos o treino?

Começar com STFT e um modelo pré-treinado, por exemplo ResNet50 com pesos ImageNet. O modelo recebe uma imagem de espectrograma e aprende a detectar `bonafide` e `spoof`. Primeiro, congelamos a rede pré-treinada e treinamos sua camada de classificação. Depois, ajustamos parte da rede com uma taxa de aprendizado menor. Os pesos ImageNet são um ponto de partida para reconhecer padrões nas imagens. [Transfer learning no Keras](https://keras.io/guides/transfer_learning/)

Quando o primeiro modelo funcionar, comparar ResNet50, EfficientNetB0 e MobileNetV3Small, usando a mesma representação de entrada, partições e critérios. Investigar também o desempenho das sete representações com uma arquitetura de referência. Salvar os escores por identificador. Comparar média, variação entre condições e entre sementes, e diferença de EER entre avaliações em condições vistas e inéditas, controlando quantidade de dados, quantidade de condições e diversidade acústica.

### Multiview dentro da P1

Testar a ideia aprovada pelo orientador em uma comparação própria, com o mesmo conjunto de gravações, usando quatro variantes.

1. Forma de onda sozinha (amostras do FLAC decodificado, processadas por uma rede 1D).
2. Log-Mel sozinho (rede 2D, inicialmente pré-treinada).
3. Forma de onda e Log-Mel juntos, concatenando as representações internas dos dois ramos.
4. Forma de onda e Log-Mel juntos, acrescentando autoatenção sobre uma sequência de representações temporais dos dois ramos.

Os dois ramos recebem a mesma gravação e, quando houver recorte temporal, o mesmo trecho. A comparação entre as variantes 3 e 4 mede o ganho da autoatenção. A comparação com 1 e 2 mede o ganho das views complementares. O artigo que motivou a ideia reportou 9,67% de EER no PA 2021, com ajuste em `progress`. Nosso protocolo reserva 2021 para avaliação externa, conforme orientação. [Huang e Pun](https://arxiv.org/pdf/2401.05614)

## P2 — ensemble homogêneo

**Pergunta:** Especializar redes iguais em condições diferentes reduz o erro em relação a repetir a mesma rede com sementes distintas?

Treinar especialistas da arquitetura escolhida, cada qual em uma sala ou condição. Comparar conjuntos de 3, 5, 7 e 9 especialistas por votação majoritária, média de probabilidades e, opcionalmente, votação ponderada. Fazer experimentos com diversidade acústica e com a mesma condição variando a semente, bootstrap, subsampling e aumento de dados. Controlar o total de exemplos e a quantidade de modelos para medir o efeito da especialização.

## P3 — ensemble heterogêneo

**Pergunta:** Quando as condições de treino são controladas, combinar arquiteturas diferentes traz um ganho adicional?

Repetir a comparação da P2 com diferentes arquiteturas. Fixar o número de especialistas e as condições usadas para medir a contribuição da diversidade arquitetural. Examinar onde os modelos erram juntos e onde um acerta o que outro erra. Os modelos desta etapa serão candidatos a especialistas da P4.

## P4 — MoE

**Pergunta:** O áudio contém informação suficiente para escolher, a cada tentativa, os especialistas mais úteis?

Congelar os especialistas da P3 e aprender a fusão. Comparar média simples, pesos estáticos aprendidos no desenvolvimento, pesos dinâmicos calculados para cada áudio e, opcionalmente, seleção Top-k. Examinar a distribuição dos pesos do gate por condição acústica e se ele atribui quase todo o peso a um único especialista (expert collapse). O multiview entra como arquitetura candidata de especialista se apresentar ganhos na P1. CMR fica como teste adicional de representação, caso seja possível treinar um estimador de canal com dados apropriados.

### Como reconhecer uma melhora

Antes de cada comparação, escolha uma métrica principal e registre os grupos que entram nela. Para o primeiro teste de generalização, uma candidata é a média dos EERs nas condições reservadas. Vamos guardar também o EER agregado e o resultado nas condições vistas. Se uma combinação tiver melhor média e pior desempenho no pior grupo, apresente os dois fatos e explicite qual critério orientou a escolha.

## Ambiente e avaliação

Usar TensorFlow com Keras. As redes de imagem pré-treinadas têm suporte no Keras Applications, com o pré-processamento próprio de cada arquitetura. Um primeiro teste pode rodar em CPU e o treino maior pode usar GPU em Linux ou WSL2. [Keras Applications](https://keras.io/api/applications/) · [Instalação do TensorFlow](https://www.tensorflow.org/install/pip)

Usar EER como métrica de comparação, min t-DCF quando houver os dados ASV correspondentes e AUC como medida complementar. Calcular os resultados com os mesmos protocolos e incluir resultados por sala e condição de dificuldade. O pacote oficial de avaliação permite calcular as métricas agregadas e por condições no PA 2021. [Pacote oficial](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

## Como separar condições antes do treino

Este é um **exemplo de protocolo para discutir com o orientador**. Os catálogos atuais preservam as divisões oficiais completas. As listas filtradas ainda precisam ser produzidas e conferidas.

### Duas avaliações para duas perguntas

**Referência com todas as condições.** Treinar nos 54.000 registros de `train`, selecionar configurações com `dev` e avaliar em `eval` de 2019. Responde como o sistema se comporta com novos locutores e com as categorias acústicas disponíveis no treino. Guarde os escores apenas depois de congelar as escolhas.

**Avaliação com condições reservadas.** Numerar `a = 0`, `b = 1`, `c = 2`. Para cada código, somar os valores das três letras e usar o resto da divisão por três como grupo. Por exemplo, `abc` soma 3 e cai no grupo 0. Já `aab` soma 1 e cai no grupo 1. Isso produz três grupos de nove combinações. Em cada grupo, cada nível de cada posição aparece três vezes.

Se reservarmos o grupo 0, os códigos serão `aaa`, `abc`, `acb`, `bac`, `bbb`, `bca`, `cab`, `cba` e `ccc`. Use as demais combinações em treino e desenvolvimento. No teste, calcule os resultados das duas partes em separado.

| Destino nessa rodada | Condições | Exemplos previstos | Uso |
| --- | ---: | ---: | --- |
| Treino | 18 | 36.000 | Aprender os pesos. |
| Desenvolvimento | 18 | 19.800 | Selecionar configurações com os mesmos códigos permitidos. |
| Teste em combinações vistas | 18 | 89.820 | Medir o erro em novos locutores com códigos conhecidos. |
| Teste em combinações reservadas | 9 | 44.910 | Medir o erro em novos locutores com códigos excluídos. |

As contagens vêm da multiplicação das quantidades por condição. As 9.900 linhas restantes do desenvolvimento ficam fora dessa rodada. Repetindo o procedimento com os grupos 1 e 2 como reservas, cada combinação será inédita uma vez. Fixe as três rodadas e as regras de seleção **antes** de consultar os resultados. O mesmo código acústico de treino e teste expressa uma categoria comum. Os áudios desses conjuntos continuam separados.

**Por que esse desenho é útil?** Os três tamanhos, os três níveis de reverberação e as três distâncias continuam presentes no treino. A pergunta é se uma combinação nova desses valores prejudica o detector. Testar um nível inteiro de reverberação ausente no treino exigiria outra divisão. Para estimar a influência dos tipos de ataque, compare as contagens AA–CC em cada grupo e declare quais fatores ficaram desbalanceados. Um teste com 18 códigos de treino também tem menos dados que o treino com 27. Inclua um controle de 36.000 exemplos distribuídos pelos 27 códigos, mantendo a proporção de classes, para investigar o efeito do volume.

### Como evitar contaminar o teste

- Antes do treino, guardar uma lista com `base,particao,id,condicao_acustica,grupo,papel` para cada rodada. Verificar se as regras de exclusão valem também para especialistas, normalização aprendida e aumento de dados.
- Manter juntas todas as versões de cada gravação. Quando houver metadados da fala de origem, verificar também a reutilização de conteúdo. A conferência de IDs e locutores já feita cobre os códigos explícitos dos CSVs de 2019.
- Escolher as configurações e a orientação dos escores pelo desenvolvimento. Usar os mesmos IDs em todas as comparações de uma rodada. Um sistema com falhas de inferência deve relatar a cobertura e investigar os exemplos ausentes antes da comparação.
- Para aprender pesos de fusão em `dev`, separar os registros que ajustam a fusão daqueles que avaliam suas opções, por exemplo com grupos de locutores disjuntos. Uma alternativa a discutir é produzir predições fora da dobra de treino de cada especialista. Nenhum especialista deve produzir exemplos para treinar o gate a partir de gravações que ele próprio memorizou.
- Antes de usar 2021, registrar a versão do modelo, os pesos e a regra do teste externo. Se a P4 usar esse resultado para redesenhar o gate, perderemos a independência da avaliação. O [guia dos catálogos](04-catalogos.md) explica o filtro de `subconjunto`.

## Experimento mínimo antes das comparações grandes

1. Abrir manualmente um NPZ e conferir o lote de oito gravações. O [guia de TensorFlow](05-tensorflow.md) traz os comandos.
2. Treinar a cabeça da ResNet50 em uma amostra pequena do treino que contenha as duas classes. Verificar se a perda diminui e se as predições variam. Decorar uma amostra pequena pode revelar que os rótulos e o otimizador estão funcionando. Isso ainda não demonstra generalização.
3. Rodar uma configuração de referência com o protocolo fixado. Comparar os erros das duas classes, o EER e os escores individuais em desenvolvimento.
4. Só depois ampliar para as comparações controladas. O [capítulo de métricas](06-modelos-e-metricas.md) mostra o cálculo e a convenção exigida pelo avaliador.

## O que cada pergunta precisa demonstrar

| Pergunta | O que variar | Comparação de controle | O que guardar para defender a conclusão |
| --- | --- | --- | --- |
| P1 | Arquitetura, representação ou diversidade de condições, uma por rodada | Primeiro manter STFT fixa e depois manter a arquitetura fixa | EER por condição, média entre sementes, diferença entre vistas e reservadas, quantidade de dados e custo de treino. |
| P2 | Número e especialização de modelos da mesma arquitetura | Mesmo número de modelos treinados sem especialização acústica, com sementes diferentes | Resultado de cada especialista e da fusão, amostras únicas e total de vezes que foram usadas. |
| P3 | Arquiteturas diferentes no conjunto | P2 com as mesmas condições, IDs e quantidade de modelos | Matriz de erros compartilhados e custo de inferência. |
| P4 | Regra de fusão para os mesmos especialistas congelados | Média simples e pesos estáticos aprendidos | EER, pesos por condição, frequência de seleção de cada especialista e custo por áudio. |

**Leitura de P3 com um exemplo inventado.** Em 100 áudios, A erra 10 e B erra 10. Se ambos erram as mesmas 10 gravações, escolher entre eles sempre mantém esses 10 erros. Se as listas de erros forem disjuntas, em cada caso existe uma resposta correta entre os dois. Essa complementaridade é uma oportunidade. Um gate ainda precisa aprender como escolher usando apenas informação disponível na inferência.

## Ficha de registro por execução

Preencha antes de apresentar resultados. Duplique a ficha para cada configuração e semente, mantendo os escores individuais fora do Git junto aos dados da execução.

| Campo | O que registrar |
| --- | --- |
| Identificador | Nome da execução, data, commit, máquina e versões dos pacotes. |
| Hipótese | Qual comparação esta execução permite fazer? |
| Dados | Partições, filtros, condições excluídas, IDs/manifestos, totais por classe e locutor, versão dos protocolos. |
| Entrada | Tipo, tamanho, normalização, recorte e aumento de dados. |
| Modelo | Pesos iniciais, camadas congeladas, tamanho do lote, otimizador, taxa de aprendizado, épocas, sementes e tratamento das classes. |
| Seleção | Critério de parada, melhor época no desenvolvimento, configuração da fusão e limiar operacional. |
| Avaliação | Escore por ID, sentido do escore, EER, AUC, min t-DCF quando aplicável, resultados por condição e custo. |
| Interpretação | Em quais condições o erro mudou? Que outra diferença entre os experimentos poderia explicar o efeito? |

[Voltar ao índice](README.md) · [Artigos e comparações](08-literatura.md)
