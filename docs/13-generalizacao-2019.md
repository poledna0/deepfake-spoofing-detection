# P1 · Generalização nas condições vistas e inéditas de 2019

[Índice](README.md) · [Linha do tempo](12-linha-do-tempo.md) · [Código e comandos](../experimentos/p1_generalizacao_2019/README.md)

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

**Ainda sem resultados reais desta etapa.** A fila foi instalada no serra2 em 30/12/2026, na sessão tmux p1-generalizacao-2019. A preparação conferiu os sete checkpoints e as duas listas de teste. A referência ASV eval contém 12.960 tentativas target, 123.930 nontarget e 116.640 spoof. O processo aguarda a memória e a ocupação permitidas antes de cada modelo. Os resultados de 1,87% da CQT, por exemplo, pertencem ao desenvolvimento da etapa de treino.

O diretório desta etapa é `~/p1-generalizacao-2019-3012/`. Configuração e log ficam em config.txt e execucao.log. O manifesto e os resultados ficam em resultados/. A pasta preparacao-10g preserva o primeiro manifesto criado com teto de 10 GiB, que aguardou recursos e foi interrompido antes de iniciar a inferência. O manifesto utilizado para a avaliação é o novo, com teto de 8 GiB.

```bash
cd ~/p1-generalizacao-2019-3012
tail -F execucao.log
```

A implementação passou nos 19 testes locais, incluindo o percurso de inferência e consolidação dos sete tipos em CPU com matrizes sintéticas. Esses testes verificam o software.

A tabela será preenchida a partir do comparacao.csv produzido após os sete modelos terminarem. Ela contém EER e min t-DCF dev, EER e min t-DCF nas condições vistas e inéditas, AUC, degradação de EER e erros com o limiar dev. O histórico de execução e as conferências acompanharão a atualização. O arquivo condicoes.csv reúne as linhas por tipo, partição e condição para gráficos e tabelas do relatório. Arquivos por ID ficam no servidor.

## O que vem depois e onde entra 2021

Esta avaliação responde a uma parte da P1. Precisamos repetir com outras sementes e grupos para estimar dispersão, comparar arquiteturas e controlar a diversidade acústica e a quantidade de dados.

O PA 2021 continua reservado à avaliação externa após o fechamento das escolhas dos experimentos, conforme a orientação. Sua geração e transferência de mapas já permitem usá-lo no momento definido pelo protocolo. O acesso ao PA Real 2019 continua pendente. Os próximos ensembles e o MoE seguem as perguntas P2 a P4.
