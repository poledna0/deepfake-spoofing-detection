# Resultados do piloto da P1

[Índice](README.md) · [Como executar](10-treino-p1.md) · [Plano P1–P4](07-plano-experimental.md)

## O que foi medido

Atualização de 30/12/2026. Os resultados abaixo medem desenvolvimento do PA 2019 simulado, grupo 0. São 36.000 gravações de treino e 19.800 de desenvolvimento, com 18 combinações acústicas permitidas. As nove combinações reservadas ficam fora desses dois conjuntos. A comparação usa a mesma semente 42, os mesmos IDs e o mesmo lote 32.

A primeira rodada foi conferida diretamente no serra2. Os sete modelos terminaram às 01h56 de 29/12. Os arquivos de desenvolvimento tinham 19.800 IDs únicos na mesma ordem. Cada modelo tinha seu checkpoint salvo, e o EER escolhido correspondia ao mínimo do histórico. Os 390.600 arquivos das sete entradas de treino e desenvolvimento foram abertos sem falhas ou matrizes constantes.

A segunda rodada dos sete modelos terminou às 00h29 de 30/12/2026 no serra2. A consulta direta ao servidor às 09h08 confirmou os sete marcadores de conclusão e os checkpoints. Recalculamos EER, AUC e min t-DCF com os escores salvos e as funções oficiais de 2019. Os valores coincidiram com os resumos. Conferimos os 19.800 IDs únicos, sua ordem idêntica entre modelos, os hashes dos catálogos e a seleção do menor EER de cada histórico. A fila registrou a liberação dos sete PIDs.

## Primeira rodada

Usamos ResNet50 com pesos ImageNet, até cinco épocas de treinamento da cabeça e até dez de ajuste do último bloco conv5. A taxa de ajuste era 0,00001, e a fase parava após três épocas sem melhorar o EER.

| Entrada | EER de desenvolvimento | min t-DCF do checkpoint escolhido | AUC |
| --- | ---: | ---: | ---: |
| CQT | 4,3333% | 0,107770 | 0,991865 |
| Log-Mel | 5,2191% | 0,130198 | 0,989388 |
| STFT | 6,6991% | 0,181765 | 0,981316 |
| Multitaper | 6,9738% | 0,181396 | 0,981105 |
| Group Delay | 7,0262% | 0,176669 | 0,982709 |
| LPC | 8,4444% | 0,213405 | 0,974082 |
| STFT de banda alta | 16,0525% | 0,398452 | 0,921636 |

As linhas estão ordenadas por EER. A posição pelo min t-DCF pode mudar. Um modelo escolhido por EER tem seu min t-DCF calculado com os escores da mesma época.

## O que mudou no ajuste completo

O código foi publicado no commit `f15e5e8`. Os espectrogramas de 224 × 224 foram reutilizados. As camadas BatchNormalization continuam congeladas.

| Escolha | Primeira rodada | Ajuste completo |
| --- | --- | --- |
| Convoluções treináveis no ajuste | Último bloco conv5 | Todas as convoluções |
| Taxa inicial de ajuste | 0,00001 | 0,00003 |
| Máximo de épocas de ajuste | 10 | 40 |
| Redução da taxa | Taxa fixa | Metade após três épocas sem melhora |
| Parada antecipada por fase | Três épocas sem melhora | Dez épocas sem melhora |
| Seleção do checkpoint | Menor EER de desenvolvimento | Menor EER de desenvolvimento |

Antes, a maior parte dos filtros aprendidos em fotografias ficava fixa. Agora eles podem se adaptar aos padrões do mapa acústico. A redução da taxa permite diminuir o tamanho dos ajustes quando a validação para de melhorar. Como alteramos várias escolhas de uma vez, o ganho observado pertence ao conjunto dessas mudanças. Isolar a contribuição de cada uma exige experimentos adicionais.

## Comparação final das duas rodadas

Os sete mapas melhoraram com o ajuste completo. A tabela mostra as métricas do checkpoint de menor EER de cada execução. Os resultados ainda são de desenvolvimento do grupo 0, com uma semente.

| Entrada | EER anterior | EER com ajuste completo | min t-DCF anterior | min t-DCF novo | Melhor época de ajuste | Épocas de ajuste executadas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CQT | 4,3333% | **1,8657%** | 0,107770 | **0,046070** | 16 | 26 |
| Log-Mel | 5,2191% | 2,6960% | 0,130198 | 0,074080 | 21 | 31 |
| Multitaper | 6,9738% | 2,7809% | 0,181396 | 0,074987 | 8 | 18 |
| LPC | 8,4444% | 3,5000% | 0,213405 | 0,094800 | 36 | 40 |
| STFT | 6,6991% | 3,9182% | 0,181765 | 0,108950 | 19 | 29 |
| Group Delay | 7,0262% | 4,7546% | 0,176669 | 0,120066 | 28 | 38 |
| STFT de banda alta | 16,0525% | 12,7778% | 0,398452 | 0,315015 | 3 | 13 |

A CQT tem o menor EER e min t-DCF. Log-Mel e multitaper estão próximos em EER. O LPC apresentou a maior queda absoluta de EER, cerca de 4,94 pontos percentuais, e chegou ao limite de 40 épocas. Os demais encerraram após dez épocas sem superar o melhor EER.

A [tabela em CSV](resultados/p1-grupo0-comparacao.csv) mantém as casas decimais para reproduzir gráficos. Nos campos de EER do CSV, 0,018657 representa 1,8657%. Os arquivos originais continuam sob `~/piloto-p1-837c536/` no serra2. O código executado na segunda rodada foi o commit `f15e5e8`. A comparação de catálogos confirmou igualdade entre as duas rodadas. A GPU apresentava outros processos na consulta final, e a conclusão da fila foi conferida pelos PIDs registrados.

## Resultado da CQT com ajuste completo

| Medida | Primeira rodada | Segunda rodada, época 16 do ajuste |
| --- | ---: | ---: |
| EER | 4,3333% | 1,8657% |
| min t-DCF | 0,107770 | 0,046070 |
| AUC | 0,991865 | 0,997757 |

A queda de EER é de **2,4676 pontos percentuais**, cerca de **56,94% de redução relativa**. O min t-DCF caiu aproximadamente **57,25%**. Esses ganhos usam a mesma validação.

O melhor EER apareceu na época 16. A época 26 completou dez épocas sem superar esse valor, acionando a parada antecipada. A época 25 teve min t-DCF de 0,042712 e EER de 1,9151%. Como o critério fixado era menor EER, o checkpoint selecionado continuou sendo o da época 16. O arquivo `melhor.json` identifica essa escolha.

Nas últimas épocas, a perda de treino caiu perto de zero, enquanto o EER de desenvolvimento permaneceu próximo de 1,9–2,1%. Esse comportamento indica que os ganhos adicionais no treino deixaram de se refletir no desenvolvimento. O histórico não estabelece a causa exata.

## Como funcionam checkpoint, parada e taxa

Ao fim de cada época, o programa avalia todo o desenvolvimento. Se o EER diminuir, salva a rede em um arquivo temporário e substitui `melhor.keras`, além de atualizar `melhor.json`, `escores_dev.csv` e o resumo por condição. Se houver empate no EER, mantém o checkpoint anterior.

Na segunda rodada, três épocas sem melhora reduzem a taxa pela metade até o mínimo de 0,0000001. Uma melhora reinicia a contagem de parada. Dez épocas consecutivas sem melhora encerram a fase. No início de cada fase, a contagem de parada recomeça. O melhor checkpoint continua sendo selecionado entre as duas fases.

O checkpoint permite carregar o modelo para inferência. A continuação automática de uma execução interrompida, com restauração da posição nos dados e dos contadores de callbacks, ainda precisa ser implementada.

## Métricas e arquivos que demonstram o resultado

O EER e o min t-DCF usam as funções originais do pacote Python v1 do ASVspoof 2019, conferido por SHA-256. O adaptador troca o sinal do logit para atender à convenção de escores maiores para gravações genuínas. A referência ASV usa somente os códigos permitidos do desenvolvimento, com taxas fixadas antes do treinamento. [Detalhes e teste de regressão](10-treino-p1.md#sentido-dos-escores-e-cálculo-do-erro)

O min t-DCF depende do modelo ASV, dos custos e dos dados utilizados. Nossos valores se referem ao desenvolvimento filtrado do grupo 0. A comparação com números publicados exige conferir essas condições.

| No serra2, sob `~/piloto-p1-837c536/` | Evidência |
| --- | --- |
| `treino-<tipo>/` | Resultado preservado da primeira rodada |
| `completo-<tipo>/` | Resultado da segunda rodada |
| `historico.csv` de cada execução | Perda, EER, AUC, min t-DCF e duração por época |
| `melhor.json` e `melhor.keras` | Época selecionada e modelo correspondente |
| `escores_dev.csv` | Um escore por gravação para recalcular as métricas |
| `config.json` | Commit, semente, parâmetros e hashes dos CSVs |
| `condicoes_dev.csv` | EER e AUC em cada combinação acústica permitida |
| `fila-completa.log` | Início e término de cada modelo e liberação do PID |
| `comparacao-completa.csv` | Comparação automática concluída dos sete modelos |

Os modelos e os escores individuais ficam no servidor. Esta página registra as métricas e o procedimento no Git. Para acompanhar uma execução cujo histórico ainda não foi criado, use `tail -F`. O `Ctrl+C` nesse comando encerra a visualização.

## O que podemos apresentar ao orientador

Uma fala possível para a reunião é “Comparamos sete representações com a mesma ResNet50 em uma divisão piloto do PA 2019. A CQT foi a melhor na primeira rodada. Ao liberar todas as convoluções e ampliar o orçamento de ajuste, o EER de desenvolvimento caiu de 4,33% para 1,87%. Ainda vamos medir como a escolha se comporta nas combinações acústicas reservadas.”

O próximo experimento proposto é avaliar os checkpoints congelados nas listas `eval_2019_vistas.csv` (89.820 áudios) e `eval_2019_ineditas.csv` (44.910 áudios), usando as funções oficiais e relatórios por condição. Antes dessa avaliação, registrar os modelos e o critério de comparação que serão avaliados, evitando escolher pelo desempenho no teste. Depois, repetir o protocolo com outras sementes e grupos para estimar a variabilidade.

Esses resultados pertencem à etapa de modelos individuais da P1. Falta fechar as configurações usando desenvolvimento, repetir com outras sementes e rodadas, comparar arquiteturas e avaliar os modelos congelados nas condições vistas e reservadas de 2019. Depois seguem os ensembles P2 e P3 e o gate P4. O acesso ao PA Real 2019 continua registrado como solicitado. O PA 2021 fica reservado à avaliação externa após o fechamento das decisões.

[Voltar ao índice](README.md)
