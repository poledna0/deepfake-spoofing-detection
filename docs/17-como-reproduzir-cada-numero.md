# 17 · Da gravação à contagem de erros

[Índice](README.md) · [Análise de complementaridade](16-complementaridade-dos-erros.md) · [Código que explica um par](../experimentos/p1_complementaridade_2019/explicar_par.py)

## O que significa dizer que um modelo acertou

Não escutamos os áudios para decidir manualmente quais previsões estavam certas. A resposta de referência vem do protocolo CM oficial, transportada para os nossos catálogos e escores pelo mesmo ID da gravação. `bonafide` significa genuíno e corresponde à classe 0; `spoof` significa replay e corresponde à classe 1. A decisão do modelo é comparada com esse rótulo.

Os arquivos de desenvolvimento têm IDs PA_D. O carregador da análise rejeita IDs de eval e confere a partição. Assim, uma linha da tabela significa sempre uma tentativa do desenvolvimento de 2019. Os locutores, condições e ataques acompanham o ID para conferência e agrupamento; eles não são entradas adicionais da rede nesta rodada.

## Percurso completo dos arquivos

```mermaid
flowchart TD
    A[FLAC e ID oficial] --> B[Conversor de representações]
    B --> C[NPZ uint8 de 224 por 224]
    D[Protocolo CM oficial] --> E[Catálogo com ID e rótulo]
    C --> F[Carregador e modelo]
    E --> F
    F --> G[Checkpoint e escores dev da mesma época]
    G --> H[Conferência das métricas oficiais]
    H --> I[Limiar dev por modelo]
    I --> J[Decisão por ID comparada ao rótulo]
    J --> K[Erros individuais e comuns entre modelos]
```

1. A [geração](03-conversao.md) calcula cada representação, quantiza em 8 bits e redimensiona para 224 × 224. O ID é preservado no nome do NPZ. O [capítulo 02](02-espectrogramas.md) explica a informação perdida nesse processo; os mapas atuais não são matrizes espectrais de precisão integral.
2. Os [catálogos](04-catalogos.md) associam ID, rótulo e caminhos relativos. A raiz dos dados fica no TXT da máquina, permitindo mover o acervo sem reescrever cada CSV.
3. O [carregador](../preparacao_dados/carregamento.py) abre a chave correta do NPZ, confere matriz e tipo, inverte o eixo de frequência para colocar as frequências altas no topo e converte para float32. Na entrada padrão, repete a matriz em três canais; não adiciona cores. A ResNet50 usa seu pré-processamento e a EfficientNet-B0 recebe a escala 0–255, com normalização incorporada. A [comparação de canais](../experimentos/p1_canais_2019/README.md) possui uma centralização própria e deve ser interpretada segundo esse protocolo.
4. O [treinador](../experimentos/p1_treino_2019/treinar.py) aprende com o train. Ao final de cada época, calcula escores no dev. Os escores e o checkpoint selecionado são guardados para a mesma época. A seleção por min t-DCF e a seleção por EER têm pastas separadas; a raiz acompanha o critério principal declarado.
5. A análise lê `config.json`, `melhor.json` e `escores_dev.csv` de cada modelo completo. Não executa novamente a rede. Confere hashes dos catálogos, referência ASV, grupo, IDs e metadados, alinha as linhas por ID e reproduz as métricas oficiais.
6. Com os escores e um limiar dev por modelo, produz a decisão binária e compara com a resposta real. As interseções desses erros geram a tabela de pares.

## Logit, escore CM e decisão são coisas diferentes

A saída da rede é `logit_spoof`: um número real, não uma probabilidade. Valores maiores indicam mais evidência de replay. Para o avaliador CM usamos `escore_cm = -logit_spoof`, cujo sentido é maior para genuíno.

Na análise de complementaridade, o limiar é escolhido no desenvolvimento pelo menor t-DCF entre os pontos aplicáveis sem separar escores empatados. A decisão é:

```python
escore_cm = -logit_spoof
pred_spoof = int(escore_cm <= limiar_cm_dev)
errou = pred_spoof != classe_real
```

Acima do limiar CM, a decisão é genuíno. No limiar ou abaixo, a decisão é replay. Os dois modelos podem ter limiares diferentes, pois suas escalas de saída são diferentes. Usar zero nos dois ou comparar diretamente seus logits não reproduziria a análise que fizemos.

O limiar de t-DCF leva em conta os custos e a referência ASV definidos no protocolo. Esses custos não são os pesos de classe usados no treinamento. Um EER é calculado ao variar o limiar para aproximar as duas taxas de erro; ele não é a porcentagem total de erros no limiar de menor t-DCF.

## Um exemplo fictício para acompanhar a regra

Considere dois modelos, ambos com limiar CM igual a −5, e uma gravação genuína, classe 0. Um logit igual a 0 produz CM igual a 0, acima do limiar, portanto a decisão é genuíno. Um logit igual a 10 produz CM igual a −10, abaixo do limiar, portanto a decisão é replay.

| Logit A | Logit B | Decisão A | Decisão B | Categoria para esse genuíno |
| --- | --- | --- | --- | --- |
| 0 | 0 | Genuíno | Genuíno | Ambos acertam |
| 10 | 0 | Replay | Genuíno | A erra, B acerta |
| 0 | 10 | Genuíno | Replay | A acerta, B erra |
| 10 | 10 | Replay | Replay | Ambos erram |

Os valores desta tabela são inventados para ensinar a regra. Para um replay, classe 1, decidir replay seria o acerto. Os dados medidos abaixo usam os escores e limiares reais salvos.

## Como saíram os 276 áudios da nossa análise

Na primeira execução, A é ResNet50+CQT e B é ResNet50+multitaper, ambos com semente 42 e grupo 0. A tabela completa corresponde a:

| | B acerta | B erra | Total |
| --- | --- | --- | --- |
| A acerta | 18.731 | 620 | 19.351 |
| A erra | **276** | 173 | 449 |
| Total | 19.007 | 793 | 19.800 |

Para chegar a 276, selecionamos os IDs cujo `errou_A` é verdadeiro e `errou_B` é falso, depois contamos essas linhas. Não subtraímos os EERs dos modelos. As contas de conferência são:

- Erros de A: 276 + 173 = 449.
- Erros de B: 620 + 173 = 793.
- Todos os exemplos: 18.731 + 620 + 276 + 173 = 19.800.
- União dos erros: 276 + 620 + 173 = 1.069.
- Jaccard dos erros: 173 ÷ 1.069 ≈ 0,1618.

Esses valores vêm dos [pares agregados](resultados/p1-complementaridade-semente42-pares.csv). Naquela tabela a ordem A/B está invertida para esse par: `modelo_a` é multitaper e `modelo_b` é CQT. Por isso os 276 aparecem em `erros_so_b`. Ao mudar a ordem de apresentação, também é necessário trocar os campos exclusivos. O novo comando de explicação faz essa conferência.

O limite ideal deixa 173 erros comuns se soubéssemos escolher a resposta correta em todos os demais casos. Isso usa o rótulo e não está disponível para um detector real. Os 620 erros exclusivos do multitaper mostram o risco de uma fusão introduzir decisões piores. Nada nessa contagem prova uma redução de EER ou min t-DCF com ensemble.

## Como conferir os IDs reais

Na máquina que possui os escores originais, use uma cópia de código que contenha o módulo `explicar_par` e execute:

```bash
python -m experimentos.p1_complementaridade_2019.explicar_par \
  --analise ~/p1-complementaridade-2019-3112/resultados/execucao_01 \
  --modelo-a resnet50_cqt \
  --modelo-b resnet50_multitaper \
  --saida ~/p1-complementaridade-2019-3112/explicacao_cqt_multitaper_01
```

O comando confere o manifesto, os hashes dos arquivos originais, os IDs, as métricas e os limiares. Recalcula as decisões a partir dos logits e compara as contagens com a tabela existente, inclusive quando a ordem A/B está invertida. Ele não aceita apenas a afirmação agregada como entrada.

A pasta nova recebe `casos.csv`, com os 19.800 IDs, rótulos, condições, logits, limiares, decisões e categoria de cada tentativa. `resumo.json` guarda as contagens reconstruídas e `concluido.json` confirma o término. Para encontrar os 276 exemplos, filtre a coluna `categoria` por `a_erra_b_acerta`. Para conferir a direção oposta, filtre `a_acerta_b_erra` e encontrará os 620. Em um par diferente, os números naturalmente mudam.

Os arquivos individuais permanecem no armazenamento do experimento; o Git recebe as tabelas agregadas e a explicação. Os caminhos do manifesto precisam continuar acessíveis. Se os escores forem movidos ou mudarem desde a análise, refaça a análise em uma saída nova e preserve a origem anterior.

**Execução confirmada em 31/12/2026.** O comando foi executado em CPU com código fixado em 19538d0, reconstruindo os 19.800 casos dos arquivos originais. As contagens coincidiram com a tabela acima, incluindo a troca de ordem A/B em relação ao CSV de pares. Os arquivos estão em `~/p1-explicacao-2019-3112/resultados/cqt_multitaper_01/`. A cópia de código dessa execução fica em `~/p1-explicacao-2019-3112/codigo/`. Os 32 testes então disponíveis passaram também no servidor. As filas de treino continuaram usando suas cópias anteriores.

## O que ainda falta para o relatório final

Precisamos concluir a comparação de canais e sementes, conferir os escores restantes e atualizar as tabelas. Depois podemos definir e testar fusões e especialistas acústicos de acordo com P2/P3. Uma escolha motivada por esses dados precisa ser avaliada com um protocolo reservado; o PA 2021 continua sem uso no ajuste. O [plano do orientador](07-plano-experimental.md) define a sequência completa e os controles que ainda faltam.

## Revisão do repositório e próximos trabalhos

Na revisão de 31/12/2026, conferimos a navegação da documentação, os caminhos locais, o carregamento de dados, os critérios de seleção e a ligação entre métricas, escores e relatórios. A página inicial ainda apontava como atual a avaliação que já terminou; ela passou a distinguir a avaliação concluída da comparação de arquiteturas em andamento. O guia histórico de treino ganhou uma indicação explícita de que usava seleção por EER. As descrições do código deixaram de sugerir que o treinador e a conferência atendiam somente ResNet50 ou STFT.

Também foi acrescentada uma conferência repetível das contas das tabelas de pares e dos links locais. Na raiz do projeto, execute:

```bash
python -m unittest discover -s experimentos -q
python -m experimentos.verificar_documentacao
```

O primeiro comando verifica o comportamento do código com casos de referência e arquivos pequenos. O segundo verifica a documentação e as tabelas públicas existentes; ele não valida as URLs externas ou as âncoras dos títulos. Esses comandos não percorrem os milhões de NPZs do servidor e não substituem a conferência dos resultados de cada execução. Nenhuma regeneração de espectrogramas foi indicada por esta revisão.

Na conferência do código, encontramos uma diferença na regra de igualdade ao limiar: os indicadores operacionais do avaliador de generalização aceitavam o CM exatamente igual ao limiar, enquanto a nova análise rejeita esse caso. Padronizamos as próximas execuções para aceitar apenas CM estritamente maior que o limiar, com teste específico para a igualdade. Isso afeta as contagens operacionais em caso de empate e não altera o cálculo oficial de EER ou min t-DCF. As tabelas históricas do capítulo 13 continuam identificando a execução original; suas colunas de rejeição/aceitação no limiar dev seguem a convenção antiga. Ao comparar esses indicadores com uma execução nova, recalcular primeiro as contagens dos escores antigos sob a mesma convenção. Os escores salvos permitem essa atualização sem retreinar.

Após acrescentar a regressão de igualdade ao limiar, a bateria local passou a ter 33 testes, todos aprovados. O verificador também confirmou os destinos locais de 31 documentos e as contas dos 14 modelos e 273 linhas da tabela de pares. Isso não representa auditoria de cada gravação do acervo nem prova de ausência de defeitos; delimita as verificações realizadas nesta revisão.

Há trabalhos úteis enquanto o treinamento prossegue:

| Trabalho | O que já podemos preparar | Dependência para concluir |
| --- | --- | --- |
| Rastrear afirmações numéricas | Reconstrução dos pares e exportação dos IDs, implementadas nesta revisão | Acesso aos escores e ao manifesto original |
| Consolidar a comparação de canais e sementes | Organização e critérios já definidos nos protocolos | Encerramento dos treinos e conferência dos novos escores |
| Completar os controles acústicos da P1 | Definir grupos, quantidade de condições e orçamento comparável | Fechar o protocolo antes de treinar novas configurações |
| Investigar fusões | Usar complementaridade para propor candidatos, sem declarar ganho | Definir dados de ajuste e avaliação e testar a fusão real |
| Preparar MoE | Estudar critérios de diversidade e seleção dos especialistas | Especialistas de P3 e protocolo de gating da P4 |

O acesso ao PA Real 2019 continua pendente. O trabalho com 2019 simulado e a reserva de 2021 permitem avançar nas etapas atuais, mas não demonstram ainda a transferência de simulação para gravações reais. Os scripts e limites temporários de execução no servidor permanecem fora desta revisão pública.
