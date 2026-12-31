# P1 · Generalização nas condições vistas e inéditas de 2019

[Índice](README.md) · [Linha do tempo](12-linha-do-tempo.md) · [Código e comandos](../experimentos/p1_generalizacao_2019/README.md)

**Nota de revisão em 31/12/2026.** Os valores históricos de EER e min t-DCF deste capítulo permanecem os da execução conferida. Nas colunas operacionais de rejeição/aceitação, essa execução aceitava o escore CM igual ao limiar dev. As próximas execuções padronizam aceitação somente acima do limiar. O [guia de reprodução](17-como-reproduzir-cada-numero.md) explica a diferença, que não muda as duas métricas oficiais. Para comparar as contagens operacionais antigas e novas, é preciso aplicar a mesma convenção aos escores salvos.

## Pergunta e relação com a orientação

O orientador pediu para treinar modelos em subconjuntos de ambientes e avaliar sua capacidade de generalizar para ambientes e condições não observados. Nesta etapa, a pergunta é quanto o erro muda ao trocar uma combinação acústica conhecida por uma combinação excluída do treino e da validação.

Usamos **ASVspoof 2019 PA simulado**. O código de três letras representa tamanho de sala, reverberação e distância. Reservar códigos testa combinações inéditas dessas categorias. Avaliar uma sala física inédita ou um nível inteiro de reverberação requer outros protocolos.

## Hipótese e escolhas antes do teste

A hipótese é que diferentes mapas preservam pistas de replay com robustez diferente à mudança acústica. Avaliamos os sete mapas da segunda rodada da P1 usando a ResNet50, o grupo 0 e a semente 42. Cada mapa usa seu checkpoint de menor EER em desenvolvimento. Todos os modelos entram na tabela, independentemente do resultado do teste.

A etapa anterior terminou. A [tabela de desenvolvimento](11-resultados-piloto.md) motiva esta avaliação e permite medir a diferença entre desempenho em desenvolvimento e no teste. Ajustes de arquitetura ou treino que usem os resultados de eval passam a ser decisões influenciadas pelo teste e precisam ser identificados no relatório.

## Dados e controles

| Conjunto | Combinações acústicas | Genuínos | Replays | Total | Finalidade |
| --- | ---: | ---: | ---: | ---: | --- |
| Treino já executado | 18 vistas | 3.600 | 32.400 | 36.000 | Aprender pesos |
| Desenvolvimento já executado | 18 vistas | 3.600 | 16.200 | 19.800 | Selecionar checkpoints e fixar limiar |
| Eval em condições vistas | 18 | 12.060 | 77.760 | 89.820 | Testar novos locutores com categorias conhecidas |
| Eval em condições inéditas | 9 | 6.030 | 38.880 | 44.910 | Testar novos locutores e combinações reservadas |

Os dois testes somam 134.730 registros CM do eval. Excluímos os arquivos sem rótulo no protocolo CM. O avaliador exige os códigos esperados e as contagens oficiais por condição, confirma separação de locutores em relação ao treino e desenvolvimento e impede IDs em comum entre os dois testes.

Os mesmos sete mapas são testados nas mesmas gravações, com lote 32 e tamanho 224 × 224. Cada modelo recebe somente seu mapa. A inferência mantém a ordem do CSV. A sequência usa um processo por tipo. No serra2, esta avaliação usa teto de 8 GiB de alocação do TensorFlow e tempo ativo alvo de 70%. A margem de início é de mais 4 GiB livres. O treino usou teto de 10 GiB. A mudança da cota de inferência permite compartilhar a placa durante a avaliação.

## Manifesto e execução

Copie e ajuste o [arquivo de configuração](../experimentos/p1_generalizacao_2019/config.exemplo.txt). A seção geral aponta para a raiz dos mapas, os catálogos originais e o arquivo ASV eval. A seção modelos contém as sete pastas de checkpoints. O arquivo original ASV esperado é ASVspoof2019.PA.asv.eval.gi.trl.scores.txt da distribuição PA 2019.

Antes de avaliar, execute o comando com --preparar indicado no [guia da etapa](../experimentos/p1_generalizacao_2019/README.md). Ele confere as entradas e cria manifesto.json em uma pasta nova. O manifesto registra o commit da avaliação, os hashes dos checkpoints e escores dev, os hashes dos catálogos e o ponto ASV de referência. Os hashes de treino e dev devem coincidir com os registrados no treinamento. As métricas dev são reproduzidas e o limiar de cada modelo é fixado nesse momento.

O segundo comando lê esse manifesto congelado e executa os sete modelos. As pastas antigas de treino são lidas para recuperar os checkpoints. Os resultados de avaliação ficam sob a pasta nova da etapa. A execução exige os mesmos hashes que constavam no manifesto.

## Métricas e interpretação

Na apresentação dos resultados desta etapa, o **min t-DCF normalizado é a métrica principal**, com EER como métrica secundária e AUC complementar. Essa prioridade acompanha a classificação oficial do ASVspoof 2019. A escolha dos checkpoints das duas rodadas já executadas foi feita pelo menor EER de desenvolvimento, conforme os históricos e o manifesto. Os valores de min t-DCF desta avaliação pertencem a esses checkpoints. [Plano oficial, seção 5](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf)

Antes de outra rodada que selecione checkpoints por min t-DCF, declarar esse critério no desenvolvimento e no código. Os checkpoints congelados desta execução seguem a seleção registrada antes da avaliação.

EER e min t-DCF usam o pacote oficial Python v1 de 2019. A AUC usa replay como classe positiva. O arquivo guarda logit_spoof e seu negativo escore_cm, que favorece gravações genuínas. A referência ASV usa o eval completo e os custos oficiais de 2019. O ponto ASV é determinado pela rotina oficial, e suas taxas ficam comuns às duas partes CM e aos sete mapas. Isso define uma comparação controlada de CM com o mesmo verificador ASV. Ela difere de recalibrar o ASV em cada subconjunto ou de usar as taxas do desenvolvimento.

O programa reporta também os erros com o limiar CM fixado no dev. O limiar usado para descrever o EER de teste é escolhido pela curva oficial do próprio teste. Os erros operacionais usam exclusivamente o limiar pré-fixado em desenvolvimento. Isso permite responder como a decisão tomada antes do teste se comporta nos novos áudios.

A degradação é a diferença de EER em pontos percentuais. Por exemplo, 2% nas condições vistas e 7% nas inéditas resulta em aumento de 5 pontos percentuais. O exemplo é ilustrativo.

O relatório por condição traz contagens, EER, min t-DCF, AUC e as duas taxas de erro com limiar dev. Os min t-DCF por condição usam a mesma referência ASV global declarada, permitindo acompanhar o detector sob um ponto ASV comum.

## Resultados

**Avaliação concluída em 30/12/2026 às 13h31 no serra2.** Os sete checkpoints foram avaliados nos dois conjuntos. Após a conclusão, conferimos os hashes congelados e os 89.820 e 44.910 IDs na ordem dos catálogos e reproduzimos EER, AUC e min t-DCF dos 14 conjuntos de escores. O verificador ASV de referência usa 12.960 tentativas target, 123.930 nontarget e 116.640 spoof.

| Entrada | min t-DCF vistas | min t-DCF inéditas | EER vistas | EER inéditas | Variação de EER em pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Multitaper** | **0,093259** | **0,094671** | 3,3926% | 3,4986% | +0,1060 |
| CQT | 0,094248 | 0,096087 | 3,6331% | 3,7131% | +0,0800 |
| STFT | 0,100238 | 0,101592 | 3,6484% | 4,0301% | +0,3817 |
| Log-Mel | 0,103799 | 0,101598 | 3,7643% | 3,6811% | −0,0833 |
| LPC | 0,115863 | 0,122158 | 4,2639% | 4,5444% | +0,2805 |
| Group Delay | 0,160743 | 0,165408 | 6,2603% | 6,5482% | +0,2879 |
| STFT de banda alta | 0,348427 | 0,350992 | 13,8043% | 14,2126% | +0,4083 |

Tabela ordenada pelo min t-DCF das condições inéditas, com finalidade descritiva. A escolha de entrada para novos sistemas deve continuar usando desenvolvimento. O [CSV completo](resultados/p1-grupo0-generalizacao-2019.csv) inclui AUC, as métricas dev e as taxas com o limiar fixado no desenvolvimento. EER e taxas de erro no CSV são frações.

O multitaper apresentou o menor min t-DCF e o menor EER nos dois testes. A CQT liderava no desenvolvimento, mas seu min t-DCF passou de 0,046070 no dev para 0,096087 nas inéditas. Isso mostra que a ordem observada no desenvolvimento pode mudar na avaliação.

As diferenças entre condições vistas e inéditas foram pequenas nesta rodada. O Log-Mel teve resultados ligeiramente melhores nas inéditas. Esse sinal não demonstra que ambientes novos sejam mais fáceis em geral. São nove combinações específicas, e a incerteza entre sementes e entre grupos ainda precisa ser estimada.

O checkpoint desta avaliação foi escolhido por EER de desenvolvimento. Os números de min t-DCF correspondem a esses mesmos checkpoints. Todos os modelos foram definidos e congelados antes de consultar os escores de teste. Os testes avaliam combinações de categorias acústicas, e os exemplos continuam sendo simulações de 2019.

O diretório desta etapa é `~/p1-generalizacao-2019-3012/`. Configuração e log ficam em config.txt e execucao.log. O manifesto e os resultados ficam em resultados/. A pasta preparacao-10g preserva o primeiro manifesto criado com teto de 10 GiB, que aguardou recursos e foi interrompido antes de iniciar a inferência. O manifesto utilizado para a avaliação é o novo, com teto de 8 GiB.

```bash
cd ~/p1-generalizacao-2019-3012
tail -F execucao.log
```

A implementação passou nos 19 testes locais, incluindo o percurso de inferência e consolidação dos sete tipos em CPU com matrizes sintéticas. Esses testes verificam o software.

A tabela foi preenchida a partir do comparacao.csv consolidado no servidor e conferido pelos escores individuais. O arquivo condicoes.csv reúne os resultados de cada combinação para gráficos e tabelas do relatório. Os arquivos por ID permanecem no servidor.

## O que vem depois e onde entra 2021

Esta avaliação responde a uma parte da P1. Precisamos repetir com outras sementes e grupos para estimar dispersão, comparar arquiteturas e controlar a diversidade acústica e a quantidade de dados.

O PA 2021 continua reservado à avaliação externa após o fechamento das escolhas dos experimentos, conforme a orientação. Sua geração e transferência de mapas já permitem usá-lo no momento definido pelo protocolo. O acesso ao PA Real 2019 continua pendente. Os próximos ensembles e o MoE seguem as perguntas P2 a P4.
