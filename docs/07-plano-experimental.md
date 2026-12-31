# Plano experimental de detecção de replay

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

**Objetivo do orientador.** Investigar se especialistas treinados em ambientes acústicos diferentes, combinados com arquiteturas variadas e uma fusão adaptativa, melhoram a detecção de replay em salas e níveis de dificuldade inéditos e na transferência do simulado para o real.

**Contribuição proposta pelo aluno e aprovada para teste.** Dentro de P1, comparar a forma de onda com Log-Mel e testar se a autoatenção ajuda a relacionar as pistas das duas entradas. Se a ideia funcionar em desenvolvimento, o modelo híbrido poderá integrar os conjuntos de especialistas. As quatro perguntas valem mesmo que a entrada híbrida não traga ganhos.

| Pergunta | O que queremos descobrir | Referência para a comparação |
| --- | --- | --- |
| P1 · modelo individual | Qual arquitetura resiste melhor à mudança de ambiente, dificuldade e base? | Uma rede individual avaliada nas mesmas condições. |
| P2 · ensemble homogêneo | Especializar redes da mesma arquitetura por condição acústica ajuda? | Um conjunto do mesmo tamanho sem especialização acústica. |
| P3 · ensemble heterogêneo | Variar também a arquitetura traz um ganho adicional? | O conjunto homogêneo da P2. |
| P4 · mistura de especialistas | Aprender pesos por áudio melhora a fusão? | As votações e fusões fixas com os mesmos especialistas da P3. |

**Regra para todas as etapas:** só os dados simulados de 2019 podem orientar treino e escolhas. Avaliar todos os sistemas predeterminados no PA 2021 depois de fechar P1 a P4. O resultado externo mede transferência. Se a melhor arquitetura em 2019 perder a liderança em 2021, registraremos essa mudança de ordem sem refazer a seleção.

## Etapa atual — generalização da P1 em 2019

A segunda rodada com ajuste completo terminou para os sete mapas em 30/12/2026. Todos melhoraram. A CQT terminou com EER de 1,87% em desenvolvimento. Consulte a [comparação com a primeira rodada](11-resultados-piloto.md) antes de interpretar a generalização.

O [novo experimento de generalização](13-generalizacao-2019.md) usa os sete modelos congelados. A [linha do tempo](12-linha-do-tempo.md) conecta a preparação, as duas rodadas de treino e o teste das condições reservadas.

**Como ler este plano.** Os itens marcados e as contagens descrevem execuções realizadas. P1 a P4 descrevem o que queremos medir. A primeira rodada usa o grupo 0 como reserva piloto. [Resumo dos modelos e das métricas](06-modelos-e-metricas.md)

- [x] Implementar sete representações e publicar o conversor na `main`.
- [x] Enviar a solicitação de acesso à extensão PA Real 2019.
- [ ] Aguardar a liberação do PA Real 2019, conferir os protocolos recebidos e preparar um catálogo separado.
- [x] Criar os catálogos (CSV) com uma linha por registro CM, identificador, caminho do FLAC, rótulo, locutor, partição, condição acústica, informação de ataque quando disponível e caminhos dos espectrogramas.
- [x] Conferir as classes por condição no PA 2019 e verificar os arquivos dos registros CM disponíveis.
- [x] Gerar os sete tipos para todas as quatro partições disponíveis no servidor (8.289.162 representações, sem falhas na geração).
- [x] Executar os catálogos no servidor e conferir correspondência com os protocolos, existência dos sete espectrogramas de cada registro CM e integridade de uma amostra de matrizes por partição. Veja o [guia dos catálogos](04-catalogos.md).
- [x] Compactar os espectrogramas e os catálogos para transferência.
- [x] Gerar e conferir três rodadas piloto de reserva de combinações acústicas em 2019.
- [x] Implementar o [treino individual com STFT e ResNet50](10-treino-p1.md) e verificar as duas fases em CPU com matrizes sintéticas.
- [ ] Confirmar com o orientador o protocolo definitivo de reserva de salas, combinações acústicas e níveis de dificuldade.
- [x] Transferir os pacotes para o servidor com GPU, conferir os arquivos e ajustar os caminhos no `config.txt` da preparação dos dados.
- [x] Testar o carregamento de um lote de STFT do treino de 2019 no TensorFlow.
- [x] Rodar o teste rápido com NPZs reais e medir o EER no desenvolvimento completo do grupo 0.
- [x] Concluir as duas rodadas dos sete mapas e reproduzir as métricas oficiais a partir dos escores salvos.
- [x] Registrar as configurações congeladas e avaliar os sete checkpoints nas condições vistas e inéditas de 2019.
- [x] Reproduzir as métricas oficiais dos 14 conjuntos de escores de teste.
- [x] Definir o protocolo seguinte de arquiteturas e sementes, com seleção principal por min t-DCF.
- [ ] Concluir a comparação de canais e sementes e definir os próximos controles acústicos.

Os quatro catálogos foram gerados com sucesso no servidor capvaresca. A cópia local teve o SHA-256 do pacote conferido contra o servidor. Os resumos JSON e os CSVs estão em `preparacao_dados/saida/` na máquina de análise. Os pacotes já foram transferidos ao serra2, e a primeira rodada dos sete modelos terminou em 29/12/2026. Os resultados estão no [registro do piloto](11-resultados-piloto.md).

| Partição | Registros CM | FLACs sem registro CM |
| --- | ---: | ---: |
| PA 2019 Train | 54.000 | 0 |
| PA 2019 Dev | 29.700 | 3.834 |
| PA 2019 Eval | 134.730 | 18.792 |
| PA 2021 Eval | 943.110 | 0 |
| **Total** | **1.161.540** | **22.626** |

Durante a geração, o conversor percorreu **1.184.166 FLACs** e produziu **8.289.162 mapas**. A diferença de 22.626 gravações vem dos arquivos sem linha CM nas duas partições indicadas. Para reproduzir o cálculo com o catálogo, multiplique 1.161.540 registros por sete caminhos. O resultado é **8.130.780 mapas vinculados aos protocolos**. Cada áudio aparece em apenas uma linha do seu CSV.

Os FLACs sem registro CM foram listados separadamente. Os modelos usarão os registros rotulados pelos protocolos oficiais. A solicitação de acesso ao **PA Real 2019** já foi enviada e aguarda liberação. Os totais acima abrangem apenas as quatro partições disponíveis.

### Distribuição por condição no PA 2019

A [análise dos catálogos](04-catalogos.md#como-conferir-as-condições-de-2019-em-outra-máquina) encontrou os mesmos 27 códigos acústicos em treino, desenvolvimento e avaliação. Cada código tem as contagens abaixo. Os três pares de partições apresentaram zero IDs de gravação e zero IDs de locutor em comum.

| Partição | Genuínos por condição | Replays por condição | Locutores por condição |
| --- | ---: | ---: | ---: |
| Train | 200 | 1.800 | 20 |
| Dev | 200 | 900 | 20 |
| Eval | 670 | 4.320 | 67 |

No treino, um classificador que sempre responde `spoof` acertaria 90% das gravações e erraria todas as genuínas. Por isso a acurácia isolada é insuficiente. O protocolo atual usa min t-DCF como critério principal e EER como métrica secundária; as primeiras rodadas selecionavam por EER e continuam identificadas assim. Os nove códigos de ataque aparecem em todas as condições, mas no treino há de 12 a 440 exemplos por combinação de condição e ataque. Ao comparar especialistas, vamos registrar também essa distribuição.

**Entre bases**, os 67 IDs de locutor de `eval_2019` se repetem no subconjunto `eval` de 2021. A interseção deste subconjunto com treino e desenvolvimento de 2019 é vazia. A frase “zero locutores em comum” vale para os três pares internos de 2019. [Como reproduzir e interpretar a conferência](04-catalogos.md#quem-fala-em-que-ambiente-e-o-que-ficou-de-fora)

Para testar combinações acústicas inéditas, precisamos excluir os códigos reservados do treino e da seleção de hiperparâmetros. A divisão oficial por si só repete os 27 códigos entre partições.

O PA 2019 simulado é necessário para estudar a transferência proposta pelo orientador. Seus códigos acústicos representam combinações de tamanho de sala, reverberação e distância. Eles devem ser interpretados conforme o protocolo oficial. A equivalência entre uma condição e uma sala física, assim como os níveis de dificuldade, depende dos metadados disponíveis. [Plano PA 2019](https://datashare.ed.ac.uk/bitstream/handle/10283/3336/asvspoof2019_evaluation_plan.pdf?sequence=1) · [Metadados PA 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

O treino e a seleção de modelos usarão o PA 2019 simulado. O PA Real 2019 e o PA 2021 servirão como avaliações externas. O PA 2021 fica reservado até o protocolo e as configurações estarem definidos, sem influenciar decisões de treino, seleção dos especialistas ou pesos de fusão. [Plano PA 2021](https://www.asvspoof.org/asvspoof2021/asvspoof2021_evaluation_plan.pdf#page=3)

## P1 — melhor modelo individual

### Ordem de execução e preparação adiantada

Atualização de prioridade em 31/12/2026: primeiro seguir P1–P4 do orientador com modelos individuais como especialistas. A extensão com multiview dentro dos experts será avaliada depois de obter o MoE de referência. A ordem abaixo representa dependências, sem datas de término prometidas.

| Ordem | Etapa | Estado registrado | O que precisa estar pronto antes |
| --- | --- | --- | --- |
| 1 | Completar P1: modelos individuais, sementes, canais e controles de condições acústicas | Parcialmente executada; há treinos e controles pendentes | Protocolos e métricas consistentes |
| 2 | P2: ensemble homogêneo especializado por condições acústicas | Planejado | Especialistas individuais e controles de quantidade/diversidade de dados |
| 3 | P3: ensemble heterogêneo especializado por condições acústicas | Planejado | Referências individuais e homogêneas, especialistas e análise de complementaridade |
| 4 | P4 de referência: MoE com os especialistas individuais de P3, inicialmente congelados | Planejado e prioritário em relação à extensão multiview | Especialistas de P3, controles de fusão estática e protocolo de ajuste do gate |
| 5 | Extensão: comparar modelos multiview por concatenação e atenção com suas referências individuais | Código estrutural e testes CPU já preparados; experimento científico não iniciado | Referência do MoE estabelecida e protocolo adicional fechado |
| 6 | Extensão: MoE cujos experts são modelos multiview | Hipótese futura; MoE ainda não implementado | MoE de referência e modelos multiview treinados e avaliados |

O [módulo multiview](../experimentos/p1_multiview_2019/README.md) foi preparado antecipadamente, com CQT + multitaper, para adiantar trabalho de engenharia. Isso não equivale a ter concluído um ensemble interno nem um MoE. Os testes sintéticos verificam funcionamento; não demonstram ganho de detecção. O [capítulo 18](18-multiview-cqt-multitaper.md) registra o que já existe e o que falta.

O MoE de referência permitirá investigar o ganho do gate sobre fusões convencionais dos mesmos especialistas. Só depois avaliaremos se mudar a entrada dos experts para multiview agrega benefício. Comparar as duas versões exige manter condições acústicas, IDs, critérios e protocolo de avaliação comparáveis, além de registrar diferenças de parâmetros e custo. O PA 2021 continua reservado e não será usado para escolher essas configurações.

**Pergunta do orientador:** qual arquitetura apresenta a melhor capacidade de generalização entre ambientes acústicos, níveis de dificuldade e bases?

### Experimentos individuais

| Comparação | O que muda | O que precisa ficar igual |
| --- | --- | --- |
| Arquitetura | ResNet50, EfficientNetB0 e MobileNetV3Small | STFT, IDs, condições, orçamento de ajuste e métricas. |
| Entrada | Cada um dos sete mapas, separadamente | Uma arquitetura de referência e as mesmas gravações. |
| Quantidade de condições | Subconjuntos crescentes de códigos acústicos disponíveis | Número total de gravações, proporção das classes e condições de teste. |
| Diversidade acústica | Grupos mais parecidos ou mais variados, com o mesmo número de códigos | Número de gravações, arquitetura, semente e regra de seleção. |
| Quantidade de dados | Frações diferentes das gravações das mesmas condições | Códigos de treino, proporção de classes e teste. |
| Transferência | Teste simulado de 2019 e teste externo de 2021 | Modelo congelado, sentido dos escores e convenção de métricas. |

Treinar uma rede por configuração. Para cada subconjunto de treino, repetir com sementes predefinidas. Uma rede individual treinada em uma única condição também serve de referência para os especialistas da P2. Registrar o desempenho médio, a dispersão entre condições e entre sementes e as diferenças de EER em pontos percentuais. Uma rede pode ter baixo erro médio e falhar de forma acentuada em um grupo. Registrar o pior grupo e seu tamanho antes de falar em robustez.

Começar com STFT e um modelo pré-treinado, por exemplo ResNet50 com pesos ImageNet. O modelo recebe uma imagem de espectrograma e aprende a detectar `bonafide` e `spoof`. Primeiro, congelamos a rede pré-treinada e treinamos sua camada de classificação. Depois, ajustamos parte da rede com uma taxa de aprendizado menor. Os pesos ImageNet são um ponto de partida para reconhecer padrões nas imagens. [Transfer learning no Keras](https://keras.io/guides/transfer_learning/)

Quando o primeiro modelo funcionar, comparar ResNet50, EfficientNetB0 e MobileNetV3Small, usando a mesma representação de entrada, partições e critérios. Investigar também o desempenho das sete representações com uma arquitetura de referência. Salvar os escores por identificador. Comparar média, variação entre condições e entre sementes, e diferença de EER entre avaliações em condições vistas e inéditas, controlando quantidade de dados, quantidade de condições e diversidade acústica.

### P1 · representação híbrida com forma de onda e Log-Mel

**Hipótese.** Um ramo que aprende diretamente das amostras pode reter variações temporais e espectrais que a média em bandas Mel e a quantização atenuam. O outro fornece uma organização explícita da energia por tempo e frequência. Vamos testar se a combinação melhora a generalização e se a autoatenção acrescenta algo à fusão simples.

| Variante | Entrada | Decisão que o experimento permite tomar |
| --- | --- | --- |
| H1 | Forma de onda decodificada do FLAC, rede 1D | Quanto conseguimos detectar só com as amostras? |
| H2 | Log-Mel, rede 2D | Quanto conseguimos detectar só com as bandas de energia? |
| H3 | H1 e H2 concatenados por instante | A fusão simples melhora o resultado em relação a cada ramo isolado? |
| H4 | A mesma sequência de H3 com autoatenção antes do resumo temporal | Relacionar trechos distantes acrescenta ganho à concatenação? |

Os quatro testes usam os mesmos IDs e as mesmas partições. Em H3 e H4, os ramos recebem o mesmo intervalo em segundos. Em H4, vamos comparar também com uma cabeça sem atenção de tamanho semelhante, para verificar se o ganho pode vir da capacidade extra. Registrar memória, tempo por áudio, parâmetros treináveis e custo de cada variante. Os [detalhes da fusão e o exemplo de atenção](06-modelos-e-metricas.md#representação-híbrida) explicam a proposta.

A proposta foi inspirada em [Huang e Pun, figura 2 e tabela VII](https://arxiv.org/pdf/2401.05614). O artigo usou `progress` de 2021 para ajuste. No projeto, todos os ajustes, inclusive a decisão sobre a entrada híbrida, usam 2019. A transferência dos espectrogramas precisa ser complementada com os [FLACs para H1, H3 e H4](05-tensorflow.md).

## P2 — ensemble homogêneo especializado por ambiente

**Pergunta do orientador:** combinar especialistas da mesma arquitetura, treinados em ambientes acústicos diferentes, melhora a generalização?

Escolher a arquitetura pelo desenvolvimento da P1. Para cada tamanho **3, 5, 7 e 9**, treinar um especialista por condição distinta em uma rodada e construir controles de igual tamanho. Incluir as duas classes em cada especialista. Conferir se os tipos de ataque têm representação suficiente.

| Grupo de comparação | Como construir | O que investiga |
| --- | --- | --- |
| Mesma condição | Uma condição de origem para todos, variando as sementes de inicialização e de embaralhamento. | Efeito de repetir o treino. |
| Dados misturados | Distribuir os mesmos IDs da rodada especializada entre redes sem separá-los por condição, mantendo o tamanho de cada treino. | Ganho de separar os dados por condição. |
| Especialistas acústicos | Uma condição por rede, com conjuntos de dificuldade e diversidade documentados. | Quando a especialização ajuda na média e nas piores condições. |
| Diversidade de amostragem | Comparar, separadamente, bootstrap, subsampling e aumento de dados em um controle fixo. | Se outras maneiras de diversificar os modelos já explicam o ganho. |

**Bootstrap** sorteia com reposição: uma gravação pode aparecer várias vezes. **Subsampling** usa uma parcela dos dados sem reposição. **Aumento de dados** aplica uma transformação a um exemplo de treino. Salve a gravação de origem de cada versão. Se a transformação simular uma condição reservada, a separação acústica da rodada será comprometida.

Comparar votação majoritária (*Majority Voting*), média das probabilidades (*Soft Voting*) e, opcionalmente, votação ponderada (*Weighted Voting*). Fixar os limiares e os pesos com desenvolvimento. Para a curva de erro da votação, guardar também a fração de votos em ataque, como detalhado no [capítulo de métricas](06-modelos-e-metricas.md).

## P3 — ensemble heterogêneo especializado por ambiente

**Pergunta do orientador:** combinar arquiteturas diferentes com especializações acústicas distintas melhora o desempenho em relação aos ensembles homogêneos?

Repetir os tamanhos **3, 5, 7 e 9** e as mesmas fusões da P2. Em cada par de comparações, manter o especialista de cada condição com os mesmos IDs, aumentos e critérios. Variar a arquitetura. No caso de três redes, uma possibilidade é usar ResNet50, EfficientNetB0 e MobileNetV3Small. Com nove especialistas, podemos ter três instâncias de cada arquitetura em condições distintas. Variar a associação entre arquitetura e condição entre repetições evita atribuir à rede um efeito da sala que recebeu.

Para medir complementaridade, fixar o limiar de cada modelo em desenvolvimento e montar uma tabela por par de especialistas e por ambiente: ambos acertam, só A acerta, só B acerta ou ambos erram. Separar também os erros em ataques e em genuínos. Se A costuma errar onde B acerta, há margem para testar uma fusão. Conferir se essa margem se traduz em melhora medida nos mesmos IDs.

## P4 — Mixture of Experts (MoE)

**Pergunta do orientador:** escolher quanto confiar em cada especialista para cada gravação supera as fusões convencionais?

Começar com os especialistas **congelados** da P3. Manter a configuração de cada conjunto de 3, 5, 7 ou 9 modelos. Aprender somente a regra de fusão e compará-la com as votações e médias da P3.

| Regra | O que recebe | O que produz |
| --- | --- | --- |
| Média simples | Escores dos especialistas | O mesmo peso para cada um. |
| Static Gating | Um vetor de pesos ajustado no desenvolvimento | Os mesmos pesos aprendidos para todos os áudios. Se for equivalente ao Weighted Voting da P3, reutilizar essa execução. |
| Dynamic Soft Gating | Características extraídas de cada gravação pelos especialistas | Um vetor de pesos que soma 1 e pode mudar a cada áudio. |
| Top-k Gating (opcional) | Pesos dinâmicos da gravação | Mantém os k maiores e renormaliza os pesos escolhidos. |

A rede de seleção (*gating network*) recebe apenas informações extraídas do áudio disponíveis no momento da inferência. Usar os códigos de ambiente depois, para conferir se os pesos variam com a acústica. Verificar também se o gate só distingue classes, se um único especialista concentra os pesos em todos os grupos (*expert collapse*) e se o especialista mais escolhido tem erro baixo naquele grupo. Um mapa de calor dos pesos médios por condição ajuda a formular a explicação. A comparação com pesos fixos e o erro por condição testam se essa adaptação é útil.

O modelo híbrido só entra como candidato a especialista se os testes da P1 o justificarem em desenvolvimento. A estimativa de resposta do canal (CMR) continua como possibilidade secundária, dependente de dados adequados para treinar o estimador.

## Próximas decisões com o orientador

- Confirmar se usamos as reservas de combinação, categoria acústica e tipo de ataque em rodadas separadas e quais metadados permitem identificar salas físicas.
- Registrar a variante de referência da P1, a divisão da validação para aprender e escolher a fusão e o orçamento por conjunto. Os tamanhos de 3, 5, 7 e 9 especialistas fazem parte da orientação. As cotas numéricas abaixo são sugestões de implementação.
- Confirmar o papel do PA Real 2019 assim que o protocolo dessa extensão estiver disponível. A solicitação enviada permite seguir com a preparação dos experimentos simulados enquanto aguardamos.

## Ambiente e avaliação

Usar TensorFlow com Keras. As redes de imagem pré-treinadas têm suporte no Keras Applications, com o pré-processamento próprio de cada arquitetura. Um primeiro teste pode rodar em CPU e o treino maior pode usar GPU em Linux ou WSL2. [Keras Applications](https://keras.io/api/applications/) · [Instalação do TensorFlow](https://www.tensorflow.org/install/pip)

Na apresentação dos resultados, usar **min t-DCF normalizado** como medida principal quando houver referência ASV, **EER** como medida secundária e **AUC-ROC** complementar. As duas rodadas já executadas selecionaram checkpoints pelo EER de desenvolvimento. Esse histórico acompanha a avaliação congelada, e a mudança do critério de seleção para uma nova rodada precisa ser declarada antes de treinar. Calcular os resultados com os mesmos protocolos e incluir resultados por sala e condição de dificuldade. O pacote oficial permite calcular as métricas agregadas e por condições no PA 2021. [Pacote oficial](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

## Como separar condições antes do treino

Este é um **exemplo de protocolo para discutir com o orientador**. Os catálogos atuais preservam as divisões oficiais completas. As [três rodadas piloto](04-catalogos.md#p1-separar-as-condições-de-treino-e-teste) já foram geradas e conferidas nos CSVs locais. Cada rodada preserva as duas classes em cada grupo. O protocolo definitivo de salas e dificuldade segue para discussão.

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

As contagens previstas foram confirmadas nas três rodadas com os CSVs locais. As 9.900 linhas restantes do desenvolvimento ficam fora dessa rodada. Repetindo o procedimento com os grupos 1 e 2 como reservas, cada combinação será inédita uma vez. Fixe as três rodadas e as regras de seleção **antes** de consultar os resultados. O mesmo código acústico de treino e teste expressa uma categoria comum. Os áudios desses conjuntos continuam separados.

**Por que esse desenho é útil?** Os três tamanhos, os três níveis de reverberação e as três distâncias continuam presentes no treino. A pergunta é se uma combinação nova desses valores prejudica o detector. Testar um nível inteiro de reverberação ausente no treino exigiria outra divisão. Para estimar a influência dos tipos de ataque, compare as contagens AA–CC em cada grupo e declare quais fatores ficaram desbalanceados. Um teste com 18 códigos de treino também tem menos dados que o treino com 27. Inclua um controle de 36.000 exemplos distribuídos pelos 27 códigos, mantendo a proporção de classes, para investigar o efeito do volume.

### E se a pergunta for sobre uma sala ou dificuldade inédita?

A orientação pede que separemos salas e condições. Vamos distinguir três testes para dizer exatamente o que cada um permite concluir.

| Teste | Regra proposta | Limite da conclusão |
| --- | --- | --- |
| Combinação acústica | Reservar 9 dos 27 códigos pelo desenho acima. | Os três níveis individuais de cada fator já apareceram. A combinação está ausente. |
| Valor de um fator | Excluir, por exemplo, todos os códigos cuja segunda letra seja `c`. Repetir com os outros níveis e fatores se previsto no protocolo. | Essa rodada mede a mudança de categoria de reverberação. Ainda não identifica uma sala física única. |
| Sala identificada | Se o metadado identificar uma sala, agrupar todas as gravações daquela sala e excluir o grupo completo do treino e de qualquer ajuste. | No catálogo atual de 2019, o código de três letras agrupa simulações. Em 2021, separar a sala ASV da sala de captura do atacante ao descrever o teste externo. |

**Dificuldade precisa de uma definição antes do teste.** Proposta inicial para discussão: medir cada um dos nove códigos de ataque de 2019 separadamente. Em uma rodada, reservar todos os ataques com determinada categoria de qualidade de reprodução, excluindo-os de treino e de ajuste. Manter os genuínos das condições permitidas como referência. No teste, confrontar os ataques reservados com os genuínos da mesma condição. Cada subconjunto deve ter as duas classes. Se reutilizar os mesmos genuínos em vários recortes, conte cada gravação uma vez na métrica agregada.

Para separar os fatores, testar primeiro a mudança de condição com ataques conhecidos, depois a de ataque em condições conhecidas e por fim a combinação dos dois. Ao reservar uma condição acústica, remover **ambas as classes** daquele código do treino e do ajuste. Atribuir nomes como fácil, médio e difícil depende de justificar uma ordem pelos metadados ou por uma regra fixada em desenvolvimento. Um código de ataque que teve EER alto no teste não pode ser usado retroativamente para criar o grupo difícil.

### Como variar o número de modelos sem confundir o resultado

**Exemplo proposto com números de 2019.** Escolha nove códigos permitidos, com 2.000 registros cada no treino. Considere a ordem dos códigos fixada antes do teste. Um primeiro desenho usa 3, 5, 7 e 9 condições completas. Ele expõe os ensembles a 6.000, 10.000, 14.000 e 18.000 gravações, respectivamente. Se o erro cair, mais dados podem explicar parte da diferença.

Para uma segunda comparação, fixe o total em **5.400 IDs diferentes** com a proporção original de um genuíno para nove ataques. Dentro de cada configuração, use exatamente os mesmos IDs nas comparações entre P2 e P3.

| Especialistas | Genuínos por especialista | Replays por especialista | Total por especialista | Total do conjunto |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 180 | 1.620 | 1.800 | 5.400 |
| 5 | 108 | 972 | 1.080 | 5.400 |
| 7 | 77 ou 78 | 693 ou 702 | 770 ou 780 | 5.400 |
| 9 | 60 | 540 | 600 | 5.400 |

Para sete especialistas, atribuir 78 genuínos e 702 ataques a uma rede e 77 genuínos e 693 ataques às outras seis. Assim, cada conjunto contém 540 genuínos e 4.860 replays. Alternar a condição com dez exemplos extras entre repetições. Distribuir os tipos de replay dentro da disponibilidade de cada grupo e registrar a regra e os IDs sorteados. Validar as cotas novamente quando houver filtros de ataque ou de locutor. Quando cada rede recebe menos exemplos, o custo por especialista também muda.

**Para isolar o número de redes**, acrescente um controle com o mesmo conjunto de gravações e as mesmas condições para todas as redes, variando apenas quantas sementes entram na média. **Para isolar a diversidade acústica**, mantenha fixo o número de redes e de IDs e varie a cobertura das categorias. Uma medida simples de diversidade é contar em quantas posições dois códigos diferem: `aaa` e `aab` diferem em uma, `aaa` e `ccc` em três. Compare a média dessa distância entre todos os pares de um grupo. É uma medida de diversidade dos códigos. Ela não mede distância física em metros.

### Como evitar contaminar o teste

- Antes do treino, guardar uma lista com `base,particao,id,condicao_acustica,grupo,papel` para cada rodada. Verificar se as regras de exclusão valem também para especialistas, normalização aprendida e aumento de dados.
- Manter juntas todas as versões de cada gravação. Quando houver metadados da fala de origem, verificar também a reutilização de conteúdo. A conferência de IDs e locutores já feita cobre os códigos explícitos dos CSVs de 2019.
- Escolher as configurações e a orientação dos escores pelo desenvolvimento. Usar os mesmos IDs em todas as comparações de uma rodada. Um sistema com falhas de inferência deve relatar a cobertura e investigar os exemplos ausentes antes da comparação.
- Para aprender pesos de fusão em `dev`, separar os registros que ajustam a fusão daqueles que avaliam suas opções, por exemplo com grupos de locutores disjuntos. Uma alternativa a discutir é produzir predições fora da dobra de treino de cada especialista. Nenhum especialista deve produzir exemplos para treinar o gate a partir de gravações que ele próprio memorizou.
- Antes de usar 2021, registrar a versão do modelo, os pesos e a regra do teste externo. Se a P4 usar esse resultado para redesenhar o gate, perderemos a independência da avaliação. O [guia dos catálogos](04-catalogos.md) explica o filtro de `subconjunto`.

## Como medir a transferência entre bases

**Durante o desenvolvimento:** dentro dos códigos permitidos, simular reservas menores em 2019 para escolher arquitetura, número de especialistas, pesos, recortes, regularização e critério de parada. Separar o conjunto de ajuste do gate do conjunto que decide qual variante usar. Antes de abrir o teste, salvar a lista de sistemas, as divisões, as sementes, a regra de seleção e o código de avaliação. Evitar escolher os especialistas de P3 com resultados do teste de P1.

**Na avaliação:** usar exatamente os mesmos pesos congelados no conjunto interno de referência de 2019 e no subconjunto externo `eval` do PA 2021. Separar os resultados por sala ASV. Quando analisar sala ou dispositivo do atacante, que só se aplica a ataques, definir os genuínos de referência conforme o protocolo e usar o [pacote oficial por condições](https://github.com/asvspoof-challenge/2021/tree/main/eval-package). Guardar os resultados do PA Real 2019 em outra tabela quando o acesso for liberado. O PA 2021 fica íntegro para teste externo, inclusive `progress` e `hidden`, sem uso em seleção, calibração, aprendizado de pesos ou definição de dificuldade.

**Na interpretação:** registrar o EER agregado e a média dos EERs por grupo, o desvio padrão entre condições e o desvio entre sementes, além do pior grupo e das contagens. Definir o conjunto de referência antes do teste. Para cada execução:

- `Δ acústico = EER em códigos reservados de 2019 − EER em códigos vistos de 2019`.
- `Δ entre bases = EER no PA 2021 eval − EER na referência interna de 2019`.

Com EER em porcentagem, as diferenças estão em pontos percentuais. Uma diferença positiva indica aumento de erro. Uma arquitetura consistentemente fraca também pode apresentar diferença pequena. Mostre os erros absolutos junto das diferenças. A transferência envolve mudanças simultâneas de sala, dispositivo e distribuição dos dados. Para a votação com poucos níveis de escore, siga as [ressalvas sobre limiares e métricas](06-modelos-e-metricas.md).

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
