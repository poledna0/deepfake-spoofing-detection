# P1 · Quais modelos erram os mesmos áudios?

[Índice](README.md) · [Código e comando](../experimentos/p1_complementaridade_2019/README.md)

O [passo a passo da gravação à contagem](17-como-reproduzir-cada-numero.md) detalha os arquivos, apresenta um exemplo fictício, demonstra as quatro categorias do par CQT/multitaper e explica como exportar os IDs reais que sustentam os números.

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

O código foi preparado em 31/12/2026. Os testes cobrem alinhamento com linhas em ordens diferentes, IDs duplicados, mistura com eval, divergências de metadados e hashes, inconsistência de escores e métricas, tratamento de empates e preservação das saídas. A primeira execução confirmada em dados reais está registrada a seguir.

### Primeira execução confirmada em 31/12/2026

A análise foi executada no serra2, em CPU, e conferida às 12h09. Foram usados os sete mapas da ResNet50 e os sete da EfficientNet-B0, todos com grupo 0 e semente 42. Os 14 modelos tinham terminado. A análise alinhou 19.800 gravações de desenvolvimento, reproduziu as métricas e gerou os 91 pares possíveis. São 273 linhas de pares, considerando a visão total e as duas classes. Os 31 testes automatizados passaram localmente e no servidor.

O código da análise ficou fixado em 2b647b1, em uma cópia isolada. Os checkouts que alimentam as filas de treino continuaram intactos. A saída completa, incluindo decisões por gravação e manifesto, permanece em `~/p1-complementaridade-2019-3112/resultados/execucao_01/`. Nenhum áudio, NPZ ou peso de rede foi carregado pela análise.

As três tabelas agregadas permitem consultar todos os modelos e pares, incluindo os menos favoráveis:

- [Métricas, limiares e erros individuais](resultados/p1-complementaridade-semente42-modelos.csv).
- [Todos os pares, separados também por classe](resultados/p1-complementaridade-semente42-pares.csv).
- [Contagem de erros por condição acústica](resultados/p1-complementaridade-semente42-condicoes.csv).

Dois exemplos ajudam a interpretar os dados. O modelo A é ResNet50 + CQT em ambos os casos.

| Modelo B | Erros de A | Erros de B | Erros comuns | Erros de A que B acerta | Jaccard dos erros |
| --- | --- | --- | --- | --- | --- |
| ResNet50 + multitaper | 449 | 793 | 173 | 276 | 0,1618 |
| EfficientNet-B0 + CQT | 449 | 748 | 287 | 162 | 0,3154 |

Nesses pontos operacionais, o multitaper acerta mais dos erros da CQT do que a outra arquitetura com a mesma CQT. Isso é um indício de complementaridade para investigar, sem demonstrar que um ensemble multitaper+CQT funcionará melhor. O multitaper também erra 620 áudios que a CQT acerta. Uma fusão inadequada pode introduzir esses erros.

Os 449 erros da CQT são contados no limiar escolhido pelo t-DCF, com 36 rejeições de genuínos e 413 aceitações de replay. Essa contagem não corresponde ao ponto EER e não deve ser convertida em um novo EER dividindo por 19.800. O EER oficial do checkpoint permanece 1,8889% e seu min t-DCF permanece 0,046172.

Os 173 erros comuns são o resultado de um seletor ideal com acesso aos rótulos. Não são uma predição de ensemble, nem seu EER ou min t-DCF. A próxima investigação de fusão precisa verificar se é possível aproveitar parte da diversidade sem acesso à resposta correta do áudio e com avaliação reservada.

Essa etapa prepara a discussão de diversidade e complementaridade de P2/P3. Os modelos atuais ainda são treinados no mesmo subconjunto acústico do grupo 0. Compará-los não demonstra especialização por salas. A criação e avaliação desses especialistas continua como trabalho posterior. O MoE continua na P4.

## Limites para interpretar os números

Os checkpoints e os limiares foram escolhidos no mesmo desenvolvimento que está sendo analisado. Portanto, os números servem para diagnóstico e planejamento. Escolher pares com base neles e avaliar novamente no mesmo conjunto não fornece uma estimativa independente de ganho. Uma futura fusão precisa de protocolo definido, separação adequada para ajuste e uma avaliação reservada.

O eval de 2019 já foi consultado em etapa anterior, e essa condição deve acompanhar novas análises nesse teste. O PA 2021 permanece reservado para a avaliação externa. Não há busca de combinações nem escolha de hiperparâmetros usando 2021 neste módulo.
