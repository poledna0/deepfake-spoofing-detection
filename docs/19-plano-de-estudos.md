# 19 · Plano de estudos da pesquisa

**Título da pesquisa: MODELAGEM DE REPRESENTAÇÕES LATENTES PARA DETECÇÃO DE ATAQUES DE AUDIO SPOOFING**

[Índice da documentação](README.md) · [Plano experimental](07-plano-experimental.md) · [Linha do tempo](12-linha-do-tempo.md)

## Objetivo deste roteiro

Construir a base para você entender o problema, ler os artigos, acompanhar o código, propor experimentos e defender as conclusões. O foco atual é detectar replay no ASVspoof PA e investigar generalização acústica. O título é mais amplo que esse recorte: síntese de voz e conversão de voz também fazem parte do contexto de audio spoofing, mas não são os ataques estudados nos experimentos PA atuais.

Este arquivo organiza o que estudar e como verificar o aprendizado. Não substitui um livro de cada assunto e não exige dominar toda a matemática antes de começar a programar. Aprofunde as lacunas conforme os exercícios revelarem dificuldade.

**Comece pela etapa 0 e siga a ordem.** Antes de avançar, produza a entrega indicada e responda à pergunta sem consultar o texto. Saber reconhecer um termo numa conversa é diferente de conseguir explicar uma decisão experimental.

## Primeiro: entender o próprio título

| Parte do título | O que você precisa compreender |
| --- | --- |
| Modelagem | Definir entradas, arquitetura, objetivo de aprendizagem, treinamento e avaliação |
| Representações | Maneiras de descrever o áudio, como waveform, espectrogramas e vetores aprendidos |
| Latentes | Características internas aprendidas pela rede, que não vêm prontas como rótulos no protocolo |
| Detecção | Produzir um escore e tomar uma decisão sobre genuíno ou ataque |
| Audio spoofing | Ataques que apresentam uma fala para tentar enganar um sistema; nosso recorte atual é replay |

Uma descrição inicial adequada é: “Investigamos maneiras de representar o áudio e aprender características que ajudem a detectar replays em condições acústicas diferentes das usadas no treinamento.” Afirmar que a rede aprendeu reverberação ou identidade de sala exige evidências adicionais; o título não garante essa interpretação.

## Como estudar e registrar o progresso

Use um caderno ou arquivo pessoal com cinco campos por assunto: definição em suas palavras, exemplo numérico, aplicação ao projeto, dúvida e exercício resolvido. Não coloque áudios, credenciais ou saídas grandes no Git para cumprir um exercício.

Em uma sessão de 60–90 minutos, uma divisão possível é leitura curta, exercício e explicação em voz alta. Considere uma etapa concluída quando conseguir executar o exercício e explicar a resposta. Repetir esse processo é mais útil do que acumular vídeos sem praticar.

| Faixa | Etapas | Prioridade |
| --- | --- | --- |
| Base de ferramentas e matemática | 1–4 | Necessária para entender os cálculos e depurar os dados |
| Áudio e problema de pesquisa | 5–7 | Necessária para entender as entradas e os ataques |
| Modelos e representações latentes | 8–11 | Necessária para entender o que treinamos |
| Métricas e método científico | 12–13 | Necessária antes de interpretar um resultado |
| Combinações e extensões | 14–16 | Estudar depois da base; os experimentos seguem P1–P4 |
| Reprodutibilidade e comunicação | 17 | Praticar desde o começo e revisar ao final |

Uma primeira organização pode reservar um bloco semanal para cada uma das etapas iniciais e mais tempo para métricas, experimentos e modelos. Não existe obrigação de uma etapa por semana. Se faltarem fundamentos de programação, permaneça mais tempo na etapa 1. As etapas de atenção e MoE podem ser estudadas conceitualmente enquanto os experimentos prioritários continuam.

## Etapa 0 · Desenhar a pesquisa antes de estudar as redes

**Estude:** o problema de replay, o objetivo do orientador, as quatro perguntas P1–P4 e a diferença entre código preparado, experimento executado e conclusão sustentada.

**Leia no projeto:** [fundamentos](01-fundamentos.md), [plano experimental](07-plano-experimental.md) e [linha do tempo](12-linha-do-tempo.md).

**Faça:** desenhe o caminho “áudio → representação → modelo → escore → avaliação”. Marque onde aparecem rótulos, locutores, condições acústicas e conjuntos de dados. Escreva uma frase para cada pergunta do professor.

**Avance quando conseguir responder:** o que queremos detectar, o que queremos generalizar e por que um resultado bom no desenvolvimento ainda não responde ao objetivo inteiro?

## Etapa 1 · Python, arquivos e matrizes

**Estude nesta ordem:**

1. Variáveis, números, strings, listas e dicionários.
2. Condicionais, laços, funções, imports e exceções.
3. Caminhos relativos e absolutos com pathlib.
4. Leitura de CSV e JSON; ambiente virtual e instalação de dependências.
5. Arrays NumPy: shape, dtype, indexação, máscaras booleanas, eixos e broadcasting.
6. Diferença entre uma cópia de dados e uma referência; diferença entre igualdade e tolerância numérica.

**Por que importa:** um caminho errado, rótulo invertido ou eixo trocado pode invalidar um treino mesmo que o programa execute.

**Faça:** abra um NPZ de exemplo, imprima chave, shape, dtype, mínimo e máximo. Construa uma matriz pequena, repita-a em três canais e verifique que os três canais são iguais. Leia um CSV e conte classes por máscara booleana. Use arquivos de exemplo pequenos; não comece percorrendo o acervo inteiro.

**Entrega:** um script curto e a explicação da diferença entre `(224, 224)`, `(224, 224, 3)` e `(8, 224, 224, 3)`. No último caso, 8 é o número de exemplos no lote.

**Material:** [introdução oficial ao NumPy](https://numpy.org/doc/stable/user/absolute_beginners.html). O [tutorial Python em português](https://docs.python.org/pt-br/3/tutorial/) serve como referência da linguagem; ele pressupõe alguma familiaridade com programação, portanto complemente com exercícios básicos se estiver começando do zero.

## Etapa 2 · Álgebra linear para entender características

**Estude:** escalares, vetores, matrizes e tensores; operações por elemento versus produto matricial; transposição; produto interno; norma; projeção; combinações lineares e dimensões compatíveis. Depois veja autovetores, valores singulares e a ideia de PCA.

Um vetor de 128 características é uma sequência de 128 números. Não significa necessariamente que cada posição corresponda a uma propriedade física nomeável. A rede pode representar uma pista por várias posições combinadas.

**Faça:** calcule à mão o produto de um vetor de duas entradas por uma matriz 2 × 3. Repita com NumPy e acompanhe os shapes. Calcule distâncias e similaridades entre três vetores inventados.

**Entrega:** um desenho de uma camada Dense como transformação entre espaços de dimensões diferentes.

**Avance quando conseguir responder:** por que concatenar dois vetores de 64 características produz 128 características, enquanto tirar a média dos dois mantém 64?

**Material de apoio:** use as seções de álgebra linear do [Dive into Deep Learning em português](https://pt.d2l.ai/). Os exemplos do livro podem usar outro framework; nesta etapa o objetivo é compreender os cálculos.

## Etapa 3 · Probabilidade e estatística

**Estude:** eventos, probabilidade condicional, distribuição, média, mediana, variância, desvio padrão, amostragem e desbalanceamento. Depois estude estimativa, intervalo de confiança, comparação pareada e reamostragem.

Distinga o desvio entre sementes do desvio entre condições acústicas. Eles descrevem fontes de variação diferentes. Uma diferença pequena entre dois números não demonstra, por si só, uma diferença consistente entre métodos.

**Faça:** em 100 exemplos, invente 90 replays e 10 genuínos. Calcule a acurácia de um classificador que sempre responde replay e quantos genuínos ele rejeita. Calcule média e desvio de resultados de três sementes fictícias, identificando que o exemplo não é resultado do projeto.

**Entrega:** explicar por que “90% de acurácia” pode ser ruim nessa distribuição e por que duas sementes ainda dão uma visão limitada da variabilidade.

**Aprofundamento posterior:** ao estudar bootstrap, pense em qual unidade foi amostrada. Áudios do mesmo locutor ou ambiente podem ser dependentes; reamostrar arquivos como se todos fossem independentes pode produzir uma impressão excessiva de precisão.

## Etapa 4 · Derivadas e otimização

**Estude:** função, inclinação, derivada, derivada parcial, gradiente e regra da cadeia. Em seguida, função de perda, descida do gradiente, taxa de aprendizagem, épocas, passos e lotes. Depois veja Adam, regularização e clipping do gradiente.

O gradiente orienta como alterar parâmetros para reduzir a perda no treino. A rede não recebe “reduza o EER do teste” como instrução direta. No nosso código, treinamos com entropia cruzada e escolhemos checkpoints por uma métrica de desenvolvimento.

**Faça:** use `L(w) = (w − 3)²`, calcule a derivada `2(w − 3)` e faça três atualizações `w ← w − taxa × gradiente`. Compare uma taxa pequena com uma grande.

**Entrega:** explicar o papel da perda, do otimizador e do critério de seleção. Eles não são o mesmo componente.

## Etapa 5 · Áudio digital e acústica básica

**Estude:** amplitude, frequência, fase, período, duração, taxa de amostragem, resolução de amplitude, canais, mono, estéreo, Nyquist, aliasing e reamostragem. Diferencie volume, potência e amplitude. Estude decibéis e a referência usada na conversão.

Depois relacione fonte sonora, sala, reverberação, resposta impulsiva, ruído, alto-falante e microfone. Um replay pode envolver a passagem por mais uma cadeia de reprodução e captura; não há uma única marca acústica universal garantida para todos os ataques.

**Faça:** calcule quantas amostras há em 2 segundos a 16 kHz: 32.000. Explique por que aumentar o número de amostras por segundo de um arquivo já limitado não recupera automaticamente frequências que foram perdidas. Abra um FLAC de exemplo e confira duração, taxa e número de canais.

**Entrega:** desenhar as cadeias de uma gravação genuína e de um replay. Explicar a diferença entre mudar a pessoa, a sala e o dispositivo.

**Leia no projeto:** [fundamentos](01-fundamentos.md) e a seção “Da amostra ao pixel” da [galeria](02-espectrogramas.md).

## Etapa 6 · Audio spoofing, ASV, CM e protocolos

**Estude:** verificação de locutor, sistema ASV, contramedida CM, bonafide, spoof, replay, síntese de fala e conversão de voz. Diferencie identificar quem fala de decidir se o áudio é genuíno. O detector CM e o verificador ASV têm funções diferentes.

Aprenda os tracks LA, PA e DF sem tratar seus protocolos como intercambiáveis. Nosso recorte é PA. Estude a distinção entre PA 2019 simulado, sua extensão de gravações reais e PA 2021. O projeto registra o acesso à extensão real de 2019 como solicitado; isso não muda a natureza simulada dos dados de 2019 usados nos treinos atuais.

**Faça:** acompanhe uma linha de protocolo CM até seu CSV e NPZ. Identifique ID, rótulo, locutor, condição e ataque. Explique por que os escores ASV necessários ao t-DCF são outra referência, não as predições CM da nossa rede.

**Entrega:** uma página comparando o que treinamos, o que usamos para selecionar e o que reservamos para avaliar.

**Fontes:** páginas oficiais do [ASVspoof 2019](https://www.asvspoof.org/index2019.html) e [ASVspoof 2021](https://www.asvspoof.org/index2021.html). Use os planos e protocolos ligados nelas para conferir o significado das condições e partições; não deduza “sala física” apenas pelo nome de um código.

## Etapa 7 · Representações de áudio e os sete mapas

**Estude nesta ordem:** Fourier e frequência; janelamento; FFT; STFT complexa; magnitude, potência e fase; escala logarítmica; relação entre tamanho da janela, passo e resolução. Não precisa começar provando a transformada, mas precisa saber o que muda ao alterar seus parâmetros.

Depois estude o objetivo e as limitações de cada entrada:

| Representação | Pergunta de estudo |
| --- | --- |
| STFT | Como observar a distribuição do conteúdo em tempo e frequência? |
| STFT de banda alta | O que muda ao conservar apenas parte das frequências? |
| Log-Mel | Como filtragem em bandas e logaritmo comprimem a representação? |
| CQT | O que significa variar a resolução em frequência ao longo da escala? |
| Multitaper | Como múltiplas janelas entram na estimativa espectral? |
| LPC | O que o modelo de predição linear representa e o que seu envelope deixa de descrever? |
| Atraso de grupo | Como a variação da fase com a frequência entra nessa representação? |

**Faça:** compare os sete PNGs do mesmo áudio. Depois compare suas matrizes, sem depender das cores da visualização. Explique a diferença entre o número de pontos da FFT e a resolução física determinada também pela janela.

**Entrega:** explicar por que redimensionar para 224 × 224 e quantizar para uint8 perde informação. Uma matriz salva em NPZ não garante que tenha preservado a precisão espectral original; no nosso acervo ela contém valores de 8 bits.

**Leia:** [galeria e parâmetros do projeto](02-espectrogramas.md), [implementação das representações](../espectrogramas/representacoes.py) e [documentação STFT do Librosa 0.11](https://librosa.org/doc/0.11.0/generated/librosa.stft.html). Os detalhes dos sete métodos devem ser estudados contra a implementação realmente utilizada.

## Etapa 8 · Aprendizado supervisionado e generalização

**Estude:** exemplos e rótulos, classificação binária, regressão logística, treino/dev/teste, hiperparâmetros, underfitting, overfitting, regularização, vazamento de dados e mudança de domínio. Entenda o que é uma referência experimental, ou baseline.

Treino atualiza os pesos. Desenvolvimento orienta seleção e ajustes. Teste reservado estima o desempenho após fechar as escolhas. Se usamos um teste para decidir a próxima configuração, essa consulta passa a fazer parte da história metodológica e precisa ser declarada.

**Faça:** desenhe uma separação por arquivo e outra por locutor/condição. Explique por que arquivos diferentes ainda podem compartilhar pessoas ou condições relevantes. Compare “locutor não visto” com “combinação acústica não vista”.

**Entrega:** explicar a função do grupo 0, que reserva códigos acústicos, e por que isso não prova sozinho desempenho em qualquer sala real.

**Leia:** [catálogos](04-catalogos.md), [generalização de 2019](13-generalizacao-2019.md) e a orientação sobre [vazamento e pré-processamento do scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html).

## Etapa 9 · Redes neurais e CNNs

**Estude:** camada Dense, ativação, ReLU, sigmoid, logit, entropia cruzada e backpropagation. Depois convolução, kernel, stride, padding, canais, receptive field, pooling, conexões residuais, Dropout e BatchNormalization.

O logit de replay é um número real; a sigmoid o leva ao intervalo de zero a um. Isso não garante que o resultado seja uma probabilidade bem calibrada. A função de perda precisa saber se recebeu logits ou valores já transformados.

**Faça:** acompanhe os shapes de entrada, mapa intermediário, vetor após pooling e saída. Explique como uma entrada cinza é repetida em três canais para uma rede pré-treinada RGB, sem criar informação nova.

**Entrega:** desenhar uma CNN simples e localizar extrator, pooling e classificador. Explicar por que uma ResNet50 e uma EfficientNet-B0 podem aceitar a mesma forma de entrada e ainda ser modelos diferentes.

**Leia no projeto:** [modelos e métricas](06-modelos-e-metricas.md) e [treinador individual](../experimentos/p1_treino_2019/treinar.py).

## Etapa 10 · Representações latentes: o centro do título

**Estude:** extração de características, feature map, embedding, espaço latente, dimensão, similaridade, separabilidade e informações indesejadas. Depois explore PCA e visualizações como t-SNE/UMAP, lembrando que a figura projetada pode distorcer relações.

Uma forma de organizar a rede é `z = f(x)` e `s = g(z)`: x é a entrada, f é o extrator, z é a representação aprendida e g produz o escore. O espectrograma calculado pelo conversor é a entrada transformada; o vetor interno aprendido pela CNN é uma representação latente. O escore final é uma decisão resumida, não todo o conhecimento do extrator.

Na ResNet50 individual atual, o pooling global da base produz um vetor de 2.048 características antes da cabeça. Essa é uma possível representação a estudar. Na arquitetura multiview preparada, as projeções e a fusão oferecem outros pontos de extração. Não precisamos de autoencoder ou VAE para chamar de latente uma característica interna aprendida por um classificador.

**Faça:** localize no modelo a camada que fornece z. Escreva suas dimensões e o que mudaria se você guardasse somente o logit em vez desse vetor. Proponha uma análise de vizinhanças por classe, locutor e condição.

**Entrega:** responder: o vetor separa genuínos e replays ou pode estar explorando sala, pessoa ou dispositivo? Que experimento ajudaria a distinguir essas hipóteses? Um gráfico bonito ou um peso alto de atenção não é suficiente para responder.

**Aprofundamento posterior:** aprendizagem contrastiva, metric learning, autoencoders, representações autossupervisionadas de áudio e adaptação de domínio. São caminhos de estudo, não requisitos para concluir as primeiras comparações da P1. O título da pesquisa não exige implementar todos eles.

## Etapa 11 · Pré-treinamento e rotina de treinamento

**Estude:** ImageNet, transferência de aprendizagem, treino do zero, congelamento, fine-tuning, estado das normalizações, class weights, seed, early stopping, redução da taxa e checkpoint. Diferencie pesos do modelo de estado do otimizador e de histórico da execução.

**Faça:** acompanhe no código a fase da cabeça e a fase de ajuste. Explique por que modificar quais camadas são treináveis exige atenção à recompilação. Confira que modelo, escores e métricas salvos pertencem à mesma época selecionada.

**Entrega:** explicar o que ocorreu quando liberamos mais convoluções e por que mudar vários parâmetros juntos não identifica qual deles causou a melhora. Comparar uma época final com o melhor checkpoint também pode produzir conclusões erradas.

**Leia:** [guia Keras de transferência e ajuste](https://keras.io/guides/transfer_learning/), [treino da P1](10-treino-p1.md), [duas rodadas iniciais](11-resultados-piloto.md) e [seleção pelos dois critérios](14-arquiteturas-e-selecao-dupla.md).

## Etapa 12 · Métricas, limiares e calibração

**Estude nesta ordem:**

1. Matriz de confusão e o significado das classes reais e previstas.
2. Rejeitar um genuíno e aceitar um replay.
3. Escore, limiar, curva de taxas, ROC/DET e AUC.
4. EER e por que ele não é simplesmente “erros divididos pelo total”.
5. t-DCF, custos, probabilidades de referência e erros do sistema ASV.
6. min t-DCF versus custo em um limiar operacional fixo.
7. Calibração e diferenças de escala entre os escores dos modelos.

No nosso protocolo, min t-DCF é o critério principal das rodadas atuais e EER é secundário. O EER e o min t-DCF podem favorecer épocas e limiares diferentes. O min t-DCF é um custo normalizado, não uma porcentagem de erros. Não acrescente o símbolo % ao seu valor como se fosse EER.

**Faça:** use o exemplo do [capítulo 17](17-como-reproduzir-cada-numero.md) para converter logits em decisões. Reconstrua as quatro categorias de um par. Explique por que a CQT teve 449 erros naquele limiar e EER de 1,8889%, sem haver contradição.

**Entrega:** explicar de onde vieram os escores ASV usados no custo, como o avaliador oficial foi verificado e por que “usar a fórmula oficial” não corrige um protocolo experimental com vazamento.

**Leia:** [métricas do projeto](06-modelos-e-metricas.md), [reprodução de cada número](17-como-reproduzir-cada-numero.md), [adaptador oficial](../experimentos/comum/avaliador_2019.py) e [calibração no scikit-learn](https://scikit-learn.org/stable/modules/calibration.html). O material externo ajuda a entender calibração; os valores oficiais ASVspoof seguem o avaliador e o protocolo do projeto.

## Etapa 13 · Planejamento experimental e leitura dos resultados

**Estude:** hipótese, variável independente, controle, ablação, orçamento de dados, comparação pareada, sementes, variação entre condições e custo computacional. Aprenda a distinguir evidência exploratória de avaliação confirmatória.

**Faça:** escreva uma ficha para uma comparação: o que muda, o que fica igual, quais dados entram, o que escolhe o checkpoint, qual avaliação será reservada e qual resultado responderia à pergunta. Compare ganhos absolutos e variação entre execuções.

**Entrega:** interpretar corretamente estes dois cálculos fictícios: EER de 4% para 2% representa queda de 2 pontos percentuais e redução relativa de 50%. Em seguida explique por que escolher o melhor de muitos candidatos no teste torna a estimativa do vencedor otimista.

Revise também comparações com capacidade diferente: dois extratores podem consumir mais parâmetros, memória e tempo do que um. Uma melhora do modelo maior não prova que a atenção, isoladamente, foi responsável.

**Leia:** [P1–P4 e cronograma](07-plano-experimental.md), [resultados iniciais](11-resultados-piloto.md) e [resultados parciais datados](15-resultados-parciais-2019.md). Reproduza pelo menos uma linha de tabela antes de tentar interpretar todas.

## Etapa 14 · Ensembles e complementaridade

**Estude:** ensemble homogêneo e heterogêneo; majority voting; soft voting; weighted voting; bagging; seeds; diversidade; calibração; stacking. Diferencie diversidade de arquitetura, de representação e de dados acústicos.

Dois modelos podem ser bons e errar os mesmos exemplos. Um modelo inferior pode acertar alguns erros do melhor, mas introduzir outros. Complementaridade cria uma oportunidade, sem garantir que uma fusão a aproveite. Com dois votos binários pode haver empate; também é necessário entender como uma regra de votação produz escores para avaliação.

**Faça:** monte uma tabela de 20 exemplos fictícios com as respostas de dois modelos. Conte ambos certos, ambos errados e erros exclusivos. Calcule o Jaccard dos erros e compare com o limite ideal que escolhe a resposta certa usando o rótulo.

**Entrega:** explicar os 276 casos reais que o multitaper acertou entre os erros da CQT e os 620 casos na direção oposta. Explicar por que os 173 erros comuns não são desempenho de um ensemble implementado.

**Leia:** [complementaridade](16-complementaridade-dos-erros.md) e [reconstrução por ID](17-como-reproduzir-cada-numero.md). Relacione com P2/P3 sem chamar os modelos atuais do mesmo grupo de especialistas por salas diferentes.

## Etapa 15 · Multiview e mecanismos de atenção

**Estude:** fusão de entradas, fusão de características e fusão de decisões; concatenação; projeção; token; query, key e value; produto interno; softmax; self-attention; cross-attention; múltiplas cabeças; residual e normalização. Estude também posição, alinhamento temporal e máscaras quando houver sequências preenchidas artificialmente.

Na self-attention, queries, keys e values são construídos da mesma sequência. Na cross-attention, uma representação consulta outra. O mecanismo combina informação conforme relações aprendidas; seus pesos, sozinhos, não provam uma explicação física. “Atenção encontrou a reverberação” é uma hipótese a investigar.

**Faça:** use dois vetores pequenos como queries e três como keys; calcule os produtos internos e uma softmax simples. Desenhe quais elementos pertencem a cada vista. Depois acompanhe por que o código preparado usa 49 tokens por ramo em vez de tratar cada amostra de áudio como token.

**Entrega:** explicar a diferença entre CQT+multitaper em votação, os dois mapas num modelo multiview e waveform+Log-Mel. Explique por que uma linha de pixels da CQT não precisa representar a mesma frequência que a mesma linha do multitaper.

**Leia:** [atenção no D2L](https://d2l.ai/chapter_attention/index.html), o artigo [Attention Is All You Need](https://arxiv.org/abs/1706.03762) depois da introdução didática e o [capítulo 18 do projeto](18-multiview-cqt-multitaper.md). O artigo original não é uma evidência de melhora para replay neste projeto; fundamenta o mecanismo.

## Etapa 16 · Mixture of Experts

**Estude:** expert, gate, pesos estáticos, pesos dependentes da entrada, soft gating, top-k, congelamento de especialistas, treinamento do gate, expert collapse, equilíbrio de uso e custo de inferência. Diferencie mistura de probabilidades, logits e características; a escolha muda o modelo e exige protocolo explícito.

Uma formulação inicial é `p(y|x) = soma_i gate_i(x) × p_i(y|x)`, com pesos não negativos que somam um, quando a combinação ocorre no espaço de probabilidades. Ela não significa que os modelos estejam calibrados nem que o gate saiba qual expert acertará.

**Faça:** compare pesos fixos `[0,5; 0,5]` com pesos `[0,8; 0,2]` para uma entrada e `[0,2; 0,8]` para outra. Pense em quais informações o gate receberia na inferência e quais rótulos só existem durante o ajuste. Proponha como identificar um gate que sempre escolhe o mesmo especialista.

**Entrega:** desenhar o MoE de referência com especialistas individuais de P3 e explicar como compará-lo com média simples ou pesos estáticos. Depois desenhar a extensão com experts multiview e identificar a mudança adicional de capacidade.

**Prioridade experimental:** primeiro P1, P2/P3 e MoE de referência; depois a extensão com experts multiview. O código de duas vistas foi adiantado, mas não equivale a um MoE concluído. Estudar atenção antes de implementar o gate não muda essa ordem.

**Leitura avançada:** [Shazeer e colaboradores, 2017](https://arxiv.org/abs/1701.06538), para conhecer uma formulação de MoE esparso em grande escala. Nosso gate de detectores não precisa copiar essa arquitetura ou escala; separar o conceito geral das escolhas daquele artigo faz parte da leitura crítica.

## Etapa 17 · Reproduzir, ler artigos e defender a pesquisa

**Estude e pratique:** Git e commits; ambientes e versões; testes; manifestos e hashes; estado de execução; logs; diferença entre RAM e VRAM; lote, throughput e leitura de disco; tabelas, figuras e escrita científica. Um limite de VRAM e pausas do processo não equivalem a uma partição rígida do processamento da GPU.

Para cada artigo, preencha uma ficha: problema, base e track, partições, pré-processamento, arquitetura, treinamento, seleção, métricas, resultados, ablações e limitações. Verifique se o resultado é de modelo individual ou fusão e se o teste foi usado para escolher a solução. Não compare números de protocolos diferentes como se fossem a mesma prova.

**Faça:** escolha um artigo do [capítulo de literatura](08-literatura.md) e resuma em uma página. Depois reproduza uma tabela nossa e explique quais arquivos sustentam cada coluna. Monte uma apresentação de cinco minutos usando o [roteiro](09-apresentacao.md).

**Entrega:** defender uma afirmação sem usar “o modelo é bom” como argumento. Diga em qual conjunto, sob qual critério, com quantas sementes, em comparação com qual referência e com quais limitações.

## Perguntas finais para verificar a base

Responda sem consultar. Se travar, retorne à etapa indicada.

| Pergunta | Rever |
| --- | --- |
| O que o protocolo oficial informa e o que a rede recebe? | 1, 6 e 8 |
| Por que mudar shape ou dtype pode prejudicar o treino? | 1 e 9 |
| Que informação a FFT, o logaritmo e o redimensionamento alteram? | 5 e 7 |
| Espectrograma, representação latente e logit são a mesma coisa? | 7, 9 e 10 |
| Uma representação que identifica a sala necessariamente detecta replay em outra sala? | 8, 10 e 13 |
| Por que treinar com entropia cruzada e selecionar por min t-DCF? | 4, 11 e 12 |
| Um EER de 2% significa 2% de erros no limiar em produção? | 12 |
| Por que não devemos ajustar o gate no PA 2021? | 8, 13 e 16 |
| O que pode dar errado ao fazer a média dos logits de redes diferentes? | 12 e 14 |
| Por que dois bons modelos podem formar uma fusão pior? | 14 |
| Qual a diferença entre atenção dentro do expert e gate entre experts? | 15 e 16 |
| Quais experimentos já foram executados e quais só têm código preparado? | 0, 13 e 17 |

## O que priorizar agora

Para acompanhar a etapa atual, concentre-se primeiro nas etapas **0–13**, principalmente nos dados, nas representações latentes, nas métricas e no planejamento. Estude **ensembles** em seguida para entender a análise que já fizemos. Atenção e MoE vêm depois da base e acompanham a sequência do orientador.

Uma boa primeira tarefa é explicar, com seus próprios desenhos, o caminho completo de um áudio até uma linha do relatório. Se conseguir mostrar de onde veio o rótulo, onde surgiu a representação latente, como o escore virou uma decisão e como avaliamos essa decisão, você já terá uma estrutura sólida para organizar o restante do estudo.

As referências externas deste roteiro foram consultadas em 31/12/2026. A documentação de bibliotecas pode mostrar uma versão diferente da instalada; para reproduzir o projeto, use as versões registradas no experimento e os arquivos de dependências do repositório.
