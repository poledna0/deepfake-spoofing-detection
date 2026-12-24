# Plano experimental de detecção de replay

O objetivo é descobrir se modelos especializados em ambientes acústicos diferentes conseguem detectar replay em condições desconhecidas. O estudo seguirá as quatro perguntas do orientador, com uma comparação adicional de representações complementares do áudio (multiview).

## Etapa atual — preparação dos dados

- [x] Implementar sete representações e publicar o conversor na `main`.
- [ ] Conferir os arquivos PA 2019 simulado, PA Real 2019, PA 2021 e seus protocolos.
- [x] Criar os catálogos (CSV) com uma linha por registro CM, identificador, caminho do FLAC, rótulo, locutor, partição, condição acústica, informação de ataque quando disponível e caminhos dos espectrogramas.
- [x] Conferir as classes por condição no PA 2019 e verificar os arquivos dos registros CM disponíveis.
- [x] Gerar os sete tipos para todas as quatro partições disponíveis no servidor (8.289.162 representações, sem falhas na geração).
- [x] Executar os catálogos no servidor e conferir correspondência com os protocolos, existência dos sete espectrogramas de cada registro CM e integridade de uma amostra de matrizes por partição. O código está em [preparacao_dados/](preparacao_dados/README.md).
- [x] Compactar os espectrogramas e os catálogos para transferência.
- [ ] Definir, com os catálogos de 2019, quais condições acústicas serão vistas no treino e quais ficarão reservadas para teste.
- [ ] Transferir os pacotes para o servidor com GPU, conferir os arquivos e ajustar os caminhos no `config.txt` da preparação dos dados.
- [ ] Testar o carregamento de um lote de STFT do treino de 2019 no TensorFlow.

Os quatro catálogos foram gerados com sucesso no servidor capvaresca.

| Partição | Registros CM | FLACs sem registro CM |
| --- | ---: | ---: |
| PA 2019 Train | 54.000 | 0 |
| PA 2019 Dev | 29.700 | 3.834 |
| PA 2019 Eval | 134.730 | 18.792 |
| PA 2021 Eval | 943.110 | 0 |
| **Total** | **1.161.540** | **22.626** |

Os FLACs sem registro CM foram listados separadamente. Os modelos usarão os registros rotulados pelos protocolos oficiais. A base PA Real 2019 ainda está pendente.

### Distribuição por condição no PA 2019

A [análise dos catálogos](preparacao_dados/README.md#como-conferir-as-condições-de-2019-em-outra-máquina) encontrou os mesmos 27 códigos acústicos em treino, desenvolvimento e avaliação. Cada código tem as contagens abaixo. Os três pares de partições apresentaram zero IDs de gravação e zero IDs de locutor em comum.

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

Treinar especialistas da arquitetura escolhida, cada qual em uma sala ou condição. Comparar conjuntos de 3, 5, 7 e 9 especialistas por votação majoritária, média de probabilidades e, opcionalmente, votação ponderada. Fazer experimentos com diversidade acústica e com a mesma condição variando a semente, bootstrap, subsampling e aumento de dados. Controlar o total de exemplos e a quantidade de modelos para medir o efeito da especialização.

## P3 — ensemble heterogêneo

Repetir a comparação da P2 com diferentes arquiteturas. Fixar o número de especialistas e as condições usadas para medir a contribuição da diversidade arquitetural. Examinar onde os modelos erram juntos e onde um acerta o que outro erra. Os modelos desta etapa serão candidatos a especialistas da P4.

## P4 — MoE

Congelar os especialistas da P3 e aprender a fusão. Comparar média simples, pesos estáticos aprendidos no desenvolvimento, pesos dinâmicos calculados para cada áudio e, opcionalmente, seleção Top-k. Examinar a distribuição dos pesos do gate por condição acústica e se ele atribui quase todo o peso a um único especialista (expert collapse). O multiview entra como arquitetura candidata de especialista se apresentar ganhos na P1. CMR fica como teste adicional de representação, caso seja possível treinar um estimador de canal com dados apropriados.

## Ambiente e avaliação

Usar TensorFlow com Keras. As redes de imagem pré-treinadas têm suporte no Keras Applications, com o pré-processamento próprio de cada arquitetura. Um primeiro teste pode rodar em CPU e o treino maior pode usar GPU em Linux ou WSL2. [Keras Applications](https://keras.io/api/applications/) · [Instalação do TensorFlow](https://www.tensorflow.org/install/pip)

Usar EER como métrica de comparação, min t-DCF quando houver os dados ASV correspondentes e AUC como medida complementar. Calcular os resultados com os mesmos protocolos e incluir resultados por sala e condição de dificuldade. O pacote oficial de avaliação permite calcular as métricas agregadas e por condições no PA 2021. [Pacote oficial](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)
