# P1 · Quais modelos erram os mesmos áudios?

[Índice](README.md) · [Código e comando](../experimentos/p1_complementaridade_2019/README.md)

## Por que preparar isso enquanto os modelos treinam

Um modelo pode ter EER baixo e cometer quase todos os mesmos erros de outro. Combinar os dois pode oferecer pouca diversidade. Outro modelo, mesmo individualmente inferior, pode acertar parte dos exemplos que o primeiro erra. Isso é uma hipótese de complementaridade, cuja utilidade depende da fusão que conseguirmos aprender ou definir.

Esta etapa pergunta quais erros os modelos atuais compartilham no desenvolvimento de 2019. Usa somente os escores já salvos de checkpoints completos. Não precisa de espectrogramas, áudio ou GPU. Assim conseguimos adiantar a análise sem competir com os treinos.

## Como a análise funciona

Primeiro, conferir que todos usaram o mesmo grupo, os mesmos catálogos, rótulos e a mesma referência ASV. Os arquivos são alinhados pelo ID oficial, sem depender da ordem das linhas. São aceitos apenas escores de desenvolvimento PA 2019. O programa reproduz o EER e min t-DCF de cada checkpoint usando as funções oficiais e confere os valores com seu resumo.

Depois, cada modelo recebe um limiar escolhido pelo menor t-DCF no próprio desenvolvimento entre os pontos que podem ser aplicados a todos os escores iguais de forma consistente. Acima do limiar CM a gravação é aceita como genuína; abaixo ou exatamente no limiar é rejeitada como replay. O limiar é único por modelo e não é reajustado separadamente por sala, condição ou classe.

Os escores empatados merecem esse cuidado porque a curva oficial inclui posições intermediárias da ordenação. Um classificador com um único limiar não pode tratar duas gravações de escore igual de maneiras diferentes. Por isso a tabela mostra tanto o min t-DCF oficial quanto o custo do limiar aplicável escolhido. Essa análise não altera o avaliador oficial nem a seleção de checkpoints dos treinos.

## Entendendo os pares

Para cada par, contar quatro situações: ambos acertam, apenas A erra, apenas B erra e ambos erram. O relatório separa também gravações genuínas e replays. Isso evita esconder o tipo de erro em uma contagem total, especialmente porque há mais replays do que gravações genuínas.

O Jaccard dos erros é a quantidade de erros comuns dividida pela quantidade de exemplos errados por pelo menos um dos modelos. Um valor próximo de um indica forte sobreposição dos conjuntos de erros nesse limiar. Um valor próximo de zero indica pouca sobreposição. Quando nenhum erra, o valor fica vazio porque a divisão não está definida. Um Jaccard baixo sozinho não determina um bom par; também importa quantos erros cada modelo comete e de qual classe.

Por exemplo, suponha que A erre 100 gravações, B erre 120 e os dois errem juntos 60. Um seletor ideal que soubesse a resposta correta de cada gravação poderia escolher o modelo certo e deixar apenas os 60 erros comuns. A redução ideal em relação ao melhor individual seria de 40 erros. Esse cálculo usa os rótulos verdadeiros e não corresponde a um seletor disponível no uso real.

O campo ganho_oraculo_sobre_melhor registra esse limite ideal em **quantidade de erros**. Ele não é uma estimativa de ganho em min t-DCF ou EER, não é resultado de ensemble e não deve aparecer como desempenho de um sistema proposto. Votação e gating podem melhorar, manter ou piorar o desempenho; precisam de seus próprios experimentos.

## Resultados e próximos passos

Os CSVs mostram as métricas individuais, os pares, os erros por condição e as decisões por gravação. O manifesto registra a origem dos arquivos. As saídas individuais ficam no armazenamento do experimento; a documentação pública pode receber tabelas agregadas conferidas.

O código foi preparado em 31/12/2026. Os testes cobrem alinhamento com linhas em ordens diferentes, IDs duplicados, mistura com eval, divergências de metadados e hashes, inconsistência de escores e métricas, tratamento de empates e preservação das saídas. Os resultados medidos precisam ser registrados após uma execução confirmada em dados reais.

Essa etapa prepara a discussão de diversidade e complementaridade de P2/P3. Os modelos atuais ainda são treinados no mesmo subconjunto acústico do grupo 0. Compará-los não demonstra especialização por salas. A criação e avaliação desses especialistas continua como trabalho posterior. O MoE continua na P4.

## Limites para interpretar os números

Os checkpoints e os limiares foram escolhidos no mesmo desenvolvimento que está sendo analisado. Portanto, os números servem para diagnóstico e planejamento. Escolher pares com base neles e avaliar novamente no mesmo conjunto não fornece uma estimativa independente de ganho. Uma futura fusão precisa de protocolo definido, separação adequada para ajuste e uma avaliação reservada.

O eval de 2019 já foi consultado em etapa anterior, e essa condição deve acompanhar novas análises nesse teste. O PA 2021 permanece reservado para a avaliação externa. Não há busca de combinações nem escolha de hiperparâmetros usando 2021 neste módulo.
