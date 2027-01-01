# P1 · Resultados parciais de arquiteturas e canais

**Registro histórico de 31/12.** A atualização de [01/01/2027](20-acompanhamento-2027-01-01.md) registra 38 treinos completos e a comparação de canais concluída. As contagens abaixo correspondem à consulta anterior e foram preservadas para a linha do tempo.

[Índice](README.md) · [Protocolo de arquiteturas](14-arquiteturas-e-selecao-dupla.md) · [Protocolo de canais](../experimentos/p1_canais_2019/README.md)

## Estado e fonte da conferência

Registro parcial de 31/12/2026, conferido no servidor às 11h49. Foram concluídos 19 dos 42 treinos programados. A contagem considera apenas processos encerrados com registro final e artefatos completos. Checkpoints de uma execução ainda em andamento não entram como resultado final desse modelo.

As métricas dos 38 checkpoints por EER e min t-DCF desses 19 treinos foram reproduzidas a partir dos escores de desenvolvimento com o avaliador oficial de 2019, coincidindo com os resumos salvos. A [tabela parcial em CSV](resultados/p1-grupo0-parcial-2026-12-31.csv) contém os checkpoints principais, selecionados pelo menor min t-DCF de desenvolvimento, incluindo o EER da mesma época. Ela registra experimento, mapa, grupo, semente, fase, época e commit.

| Experimento | Concluídos | Situação na consulta |
| --- | --- | --- |
| EfficientNet-B0, semente 42 | 7 de 7 | Concluído |
| ResNet50, semente 42 | 7 de 7 | Concluído |
| EfficientNet-B0, semente 43 | 2 de 7 | Multitaper em ajuste |
| ResNet50 de um canal, semente 42 | 3 de 7 | LPC retomado, terceira época da cabeça registrada |
| ResNet50 de três canais, semente 42 | 0 de 7 | Aguardando o primeiro braço de canais |
| ResNet50, semente 43 | 0 de 7 | Aguardando a comparação de canais |

Os testes rápidos de funcionamento não entram na contagem de 42. Faltam 23 treinos completos, incluindo os dois em execução. Este documento é um retrato datado, não uma consulta automática das filas.

## Perguntas, dados e seleção

Esta rodada investiga duas questões da P1: como arquitetura e semente afetam o desempenho individual e se adaptar a entrada da mesma rede para um canal difere de repetir o cinza em três canais. Todas as comparações usam o grupo 0, com 36.000 gravações de treino e 19.800 de desenvolvimento de 2019. Os sete mapas permanecem no protocolo.

O checkpoint principal é escolhido pelo min t-DCF dev; EER é apresentado para a mesma época. O melhor checkpoint por EER também é preservado separadamente. Não se deve escolher retrospectivamente qual critério publicar conforme o resultado mais favorável. A comparação de canais usa centralização comum e pesos adaptados, conforme seu protocolo; sua comparação direta com as rodadas convencionais envolve também essa mudança de pré-processamento.

## Comparação completa de arquiteturas com semente 42

Todos os números abaixo são de desenvolvimento. Quanto menor, melhor.

| Mapa | ResNet50 min t-DCF | EfficientNet-B0 min t-DCF | ResNet50 EER (%) | EfficientNet-B0 EER (%) |
| --- | --- | --- | --- | --- |
| STFT | 0,105565 | 0,079380 | 4,1142 | 3,1667 |
| STFT alta | 0,310596 | 0,326188 | 12,9182 | 13,4383 |
| Multitaper | 0,074072 | 0,093392 | 2,9182 | 3,2515 |
| LPC | 0,097844 | 0,112681 | 3,5556 | 4,4151 |
| Atraso de grupo | 0,114426 | 0,114205 | 4,8889 | 4,2778 |
| Log-Mel | 0,071776 | 0,079651 | 2,8071 | 3,3565 |
| CQT | 0,046172 | 0,068218 | 1,8889 | 2,7716 |

A ResNet50 apresentou menor min t-DCF em cinco dos sete mapas nessa semente. A EfficientNet-B0 melhorou STFT e apresentou uma diferença pequena a favor no atraso de grupo. Isso é uma observação desta configuração, sem demonstração de significância ou superioridade geral entre arquiteturas.

A CQT produziu o menor min t-DCF nas duas arquiteturas. A rodada anterior com seleção por EER tinha CQT com EER de 1,8657% e min t-DCF de 0,046070. Portanto, a nova ResNet50 CQT não estabeleceu uma melhora sobre essa referência. O conjunto de comparações ainda procura estabilidade e controles, além de ganhos absolutos.

## Canais e semente 43 ainda incompletos

O braço de um canal produziu, entre os mapas já completos, multitaper com min t-DCF de 0,065137 e EER de 2,5556%. Falta o braço equivalente de três canais para atribuir uma diferença ao formato da entrada. Esses resultados não demonstram benefício de um canal por si só. A adaptação preserva pesos originalmente RGB; ela não equivale a pré-treinar a rede em um acervo cinza.

Há dois mapas concluídos da EfficientNet-B0 com semente 43 no CSV. Os demais ainda não permitem uma comparação completa das duas sementes. Duas sementes, mesmo depois de concluídas, fornecem uma avaliação descritiva limitada da variabilidade.

## Interrupção e preservação dos resultados

A comparação de canais parou em 30/12/2026 às 19h21, durante o início do LPC, por um erro do interpretador na leitura concorrente do cabeçalho NPY. Não houve indicação de falta de VRAM nesse erro. Os três modelos já concluídos permaneceram preservados.

A retomada ocorreu em 31/12/2026 às 11h44. A tentativa LPC incompleta foi arquivada e esse mapa foi reiniciado. Para os processos restantes dessa fila, a leitura NPY foi serializada. Uma conferência de 500 arquivos LPC com oito threads produziu matrizes idênticas à leitura serial, sem erros. A retomada preserva dados, classes, protocolo e seleção de checkpoints. A alteração afeta o carregamento e pode mudar o tempo de execução, que não deve ser tratado como uma comparação controlada de velocidade.

Os ajustes temporários de distribuição das GPUs e seus scripts operacionais permanecem somente no servidor, conforme solicitado. O treinamento em andamento continua usando a versão de código registrada para sua execução.

## O que os dados já permitem afirmar

O ajuste completo da rodada anterior melhorou os sete mapas em relação à configuração inicial. Como várias opções mudaram juntas, esse resultado sustenta a configuração conjunta e não isola a causa do ganho. Na nova comparação de arquiteturas, a ResNet50 é a referência mais forte em cinco mapas na semente 42. CQT e multitaper seguem como candidatos para aprofundamento.

A avaliação já concluída da rodada anterior mostrou multitaper ligeiramente melhor que CQT nas condições inéditas de 2019, apesar da vantagem da CQT no desenvolvimento. A [avaliação de generalização](13-generalizacao-2019.md) contém esses números. Ela usa checkpoints anteriores, portanto não é uma avaliação dos novos modelos desta tabela.

Ainda faltam a comparação completa de canais, a segunda semente da ResNet50 e os demais mapas da EfficientNet-B0 com semente 43. Não há resultado de ensemble ou MoE nesta rodada. O PA 2021 continua reservado para avaliação externa após o fechamento das decisões. Como o eval 2019 já foi consultado antes desta rodada, qualquer nova análise nesse mesmo teste deverá declarar essa condição.

## Prazo e fechamento da etapa

Às 11h49 de 31/12, a previsão operacional era de mais 24 a 36 horas, principalmente pelos 18 modelos que ainda dependem da sequência da segunda fila. Essa estimativa pressupõe continuidade após a correção, depende da parada antecipada e da carga compartilhada e não é um prazo garantido.

Ao concluir, conferir os marcadores finais, reproduzir novamente as métricas dos checkpoints restantes e publicar a tabela completa, identificando a época escolhida por cada critério. A discussão final deve comparar sementes e canais sem selecionar apenas os mapas favoráveis. Até lá, todos os resultados deste capítulo permanecem parciais.
