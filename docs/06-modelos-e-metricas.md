# 06 · Como o modelo aprende e como medimos seus erros

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

## A primeira referência

Um **baseline** é o sistema de referência usado para medir o valor de uma mudança. A proposta é começar pela STFT de banda inteira com ResNet50. Esse experimento responde quanto um único modelo consegue fazer com uma única entrada. Precisamos desse número para julgar o ganho de adicionar especialistas.

Imagine um lote de oito gravações. O carregador entrega oito imagens e oito classes. Uma **convolução** aplica o mesmo filtro em várias regiões de uma imagem. Um filtro pode responder a uma borda e outro a uma sequência de faixas. Camadas posteriores combinam esses padrões. Uma conexão residual, característica da ResNet, permite somar a entrada de um bloco à transformação aprendida pelo bloco quando as dimensões são compatíveis. [He et al., ResNet](https://arxiv.org/abs/1512.03385)

### Como será o treino

1. **Extrair características.** Carregar uma ResNet50 com pesos aprendidos em imagens do ImageNet e remover a camada de classes originais. Vamos testar se as características aprendidas em imagens ajudam na tarefa acústica.
2. **Treinar a cabeça.** Congelar os pesos da base, resumir cada canal da saída espacial pela média e treinar uma camada com um escore por gravação. Uma sigmoide transforma um valor real em um número entre 0 e 1. Nesta proposta, um valor alto favorece `spoof`.
3. **Medir o erro de treino.** Uma opção inicial é a entropia cruzada binária. Em um ataque verdadeiro, prever 0,9 custa aproximadamente −ln(0,9) = 0,105. Prever 0,1 custa −ln(0,1) = 2,303. O otimizador modifica os pesos treináveis para reduzir a perda média.
4. **Validar.** Um lote é um grupo de exemplos. Uma época percorre o conjunto de treino definido. Ao fim de cada época, medir no desenvolvimento e guardar o melhor ponto segundo um critério previamente escolhido.
5. **Ajustar parte da rede.** Se decidirmos fazer *fine-tuning*, liberar alguns blocos, recompilar com taxa de aprendizado menor e preservar o modo de inferência das camadas de normalização em lote. Registrar separadamente o resultado dessa etapa. [Guia de transferência do Keras](https://keras.io/guides/transfer_learning/)

A semente controla parte da aleatoriedade da inicialização e do embaralhamento. Repetições com sementes diferentes mostram quanto o resultado varia. Um **hiperparâmetro**, como o tamanho do lote ou a taxa de aprendizado, é uma escolha de quem treina. Um **peso** é aprendido com exemplos.

### Por que comparar três redes?

| Rede proposta | Como explicar à banca | O que observar |
| --- | --- | --- |
| ResNet50 | As conexões residuais oferecem um caminho direto para a informação atravessar blocos da rede. | Desempenho da primeira referência e custo para ajustar os blocos finais. |
| EfficientNetB0 | A família estuda o equilíbrio entre profundidade, largura e resolução. B0 é a versão de referência da família. | Se o erro se mantém baixo com outro desenho de blocos e orçamento de parâmetros. |
| MobileNetV3Small | A arquitetura usa operações econômicas voltadas para máquinas com recursos limitados. | Quanto tempo e memória economiza e quanto muda o EER. |

Essas redes esperam pré-processamentos próprios. Para a ResNet50 do Keras, use o pré-processamento da família ResNet sobre a entrada 0–255. Para as outras redes, verifique se já existe reescala dentro da arquitetura. Aplicar uma segunda divisão por 255 mudaria o intervalo recebido pelo modelo. [ResNet](https://keras.io/api/applications/resnet/) · [EfficientNet](https://keras.io/api/applications/efficientnet/) · [MobileNetV3](https://keras.io/api/applications/mobilenet/)

## Três ideias que vale distinguir

| Pergunta | Técnica | Exemplo |
| --- | --- | --- |
| O que um modelo vê? | Múltiplas vistas (*multiview*) | Um ramo lê a forma de onda e outro lê Log-Mel do mesmo áudio. |
| Como juntar decisões de vários modelos? | Conjunto de modelos (*ensemble*) | Três classificadores dão escores e calculamos a média. |
| Qual especialista merece mais peso para esta gravação? | Mistura de especialistas (MoE) | Uma rede aprende pesos que variam com a entrada. |

Na proposta multiview, a concatenação coloca os vetores dos dois ramos lado a lado. Na variante com autoatenção, cada trecho pode consultar outros trechos da sequência para formar sua representação. Isso pode relacionar uma mudança breve a um padrão mais longo. Para demonstrar um ganho, temos de comparar com a mesma dupla de ramos sem atenção. A resolução fixa dos mapas exige cuidado ao alinhar o tempo com o FLAC. [Huang e Pun](https://arxiv.org/pdf/2401.05614)

## Representação híbrida

**A ideia do projeto.** Vamos testar se observar o mesmo trecho de duas formas melhora a detecção de replay. Forma de onda, ou *waveform*, é a sequência de amplitudes do áudio. FLAC é o formato de armazenamento. A rede recebe os números decodificados. Log-Mel resume a potência em bandas de frequência e aplica uma escala logarítmica.

Por que usar os dois se o Log-Mel vem da própria onda? Pense no que acontece quando juntamos frequências em 40 bandas. Dois sinais podem distribuir a energia de forma diferente dentro de uma banda e acabar com médias parecidas. A representação por potência também descarta a fase. Uma rede que lê as amostras pode explorar essas diferenças. Já o Log-Mel entrega o padrão de energia organizado desde o início. **A hipótese é que essas duas formas de apresentar o sinal favoreçam aprendizados diferentes.** A combinação também pode ser redundante ou aumentar o sobreajuste. É por isso que vamos medir o efeito de cada ramo separadamente.

### Da gravação à decisão

```mermaid
flowchart TD
    A[Uma gravação identificada pelo CSV] --> B[Decodificar o FLAC e escolher o trecho]
    B --> C[Rede 1D sobre a forma de onda]
    B --> D[Calcular Log-Mel desse mesmo trecho]
    D --> E[Rede 2D sobre o Log-Mel]
    C --> F[Alinhar no tempo e concatenar características]
    E --> F
    F --> G[H3: resumo temporal]
    F --> H[H4: autoatenção e resumo temporal]
    G --> I[Classificador de H3]
    H --> J[Classificador de H4]
```

**Leia o desenho como dois experimentos.** H3 e H4 são modelos alternativos. O par de ramos fornece a entrada de cada um. Se um ramo emitir o dobro de posições do outro, alinhe ambos pelos tempos em segundos antes de concatenar. Preserve a ordem com informação de posição ou trechos temporais contextualizados para que a atenção consiga distinguir o começo do fim. Os [quatro testes de P1](07-plano-experimental.md#experimentos-individuais) incluem também cada ramo sozinho.

Imagine que a primeira rede resuma um trecho em 50 instantes, com 64 números por instante. A segunda gera 50 instantes com 128 números cada após o alinhamento. Juntando as colunas correspondentes, obtemos uma sequência de tamanho `50 × 192`. Cada uma das 50 posições conserva pistas dos dois ramos. Esses tamanhos são ilustrativos. Se tirássemos a média do tempo antes de juntar os ramos, perderíamos a posição de cada trecho.

### Como explicar a autoatenção em uma reunião

Imagine uma reprodução que apresente três pistas possíveis, em momentos separados:

- **No início**, há uma alteração breve nas frequências mais altas.
- **No meio**, uma transição no sinal acontece de forma diferente do esperado.
- **No final**, parte do som persiste durante uma pausa.

Na autoatenção (*self-attention*), cada posição cria uma consulta (*query*), uma chave (*key*) e um conteúdo (*value*). A consulta de uma posição é comparada com as chaves das demais. As similaridades passam por uma normalização e viram pesos. Com esses pesos, cada posição combina conteúdos da sequência. Isso permite que a representação do início incorpore informação do fim, mesmo que os dois estejam afastados no tempo.

Em um exemplo de três posições, pesos `[0,2; 0,1; 0,7]` para a consulta do início indicam que a contribuição do final é a maior nessa operação. Mudar a consulta pode mudar os pesos. A rede aprende essas relações com a tarefa de classificação. As três pistas da história são exemplos para visualização, e os pesos sozinhos não demonstram que o modelo identificou uma reverberação. Para investigar a hipótese, compare H4 com H3 nos mesmos áudios. [Vaswani et al., seção 3.2](https://arxiv.org/abs/1706.03762)

### O que muda do artigo para a nossa proposta?

[Huang e Pun, figura 2 e seção III](https://arxiv.org/pdf/2401.05614) extraem características aprendidas do sinal e as concatenam com as características Mel antes da autoatenção. Vamos testar uma adaptação com dois ramos e alinhamento temporal explícito. Precisamos definir como manter essa correspondência ao recortar ou redimensionar o áudio. Esse modelo ainda está no planejamento.

| Mecanismo | O que recebe peso? | Exemplo de pergunta |
| --- | --- | --- |
| Autoatenção de H4 | Posições da sequência de características do áudio | Que outros trechos ajudam a interpretar este trecho? |
| Gate do MoE na P4 | Saídas de especialistas já treinados | Quais detectores parecem mais úteis para esta gravação? |

## Um exemplo para distinguir as três estratégias

Considere três replays diferentes da mesma frase. Na **P2**, poderíamos treinar três ResNets em três grupos acústicos. Na **P3**, poderíamos manter os grupos e substituir duas ResNets por redes diferentes. Na **P4**, manteríamos esses três especialistas fixos e testaríamos se os pesos escolhidos pelo gate mudam entre as três reproduções. Esse exemplo ilustra o que varia entre as fases. Para medir o efeito, cada gravação precisa ser avaliada pelos modelos comparados.

## Como combinar decisões

Um ensemble **homogêneo** usa a mesma arquitetura em todos os especialistas. As diferenças podem vir das condições de treino, amostras ou sementes. Um ensemble **heterogêneo** combina arquiteturas distintas. Se todos errarem sempre nas mesmas gravações, combinar seus votos pode ajudar pouco. A análise precisa guardar os escores de cada gravação para identificar esses erros compartilhados.

- **Votação majoritária:** cada especialista aplica um limiar e vota. Vence a classe com mais votos.
- **Média:** combinamos os escores antes de aplicar o limiar. Um valor de 0,51 e outro de 0,99 têm influências diferentes.
- **Pesos estáticos:** os pesos podem ser ajustados no desenvolvimento. Uma vez definidos, valem para todas as gravações.

## O que é um MoE?

MoE significa *Mixture of Experts*, ou mistura de especialistas. Na proposta do orientador, cada especialista será um classificador treinado em determinada sala ou condição acústica. Um modelo pode ter aprendido com ambientes pequenos e outro com ambientes reverberantes. Na avaliação, todos recebem informações do mesmo áudio e estimam se ele contém replay.

A **fusão** junta os escores. Na fusão mais simples, os três especialistas têm o mesmo peso para qualquer áudio. No MoE, uma rede pequena chamada **gate** olha para o áudio por meio das informações dos especialistas e calcula pesos que podem mudar de uma gravação para outra. Uma maneira simples de começar é rodar os três especialistas em todo áudio e multiplicar seus escores pelos pesos do gate. [Artigo original sobre mistura de especialistas](https://people.eecs.berkeley.edu/~jordan/papers/mixtures-of-experts.pdf)

```mermaid
flowchart TD
    Audio[Um áudio FLAC] --> Mapas[Representação ou conjunto de views]
    Mapas --> Especialistas[Três especialistas calculam escores]
    Especialistas --> Gate[Gate calcula os pesos para este áudio]
    Especialistas --> Resultado[Combinação dos escores]
    Gate --> Resultado
    Resultado --> Escore[Escore final de replay]
```

Imagine que os três especialistas deram os escores `0,80`, `0,30` e `0,60`. Digamos que o gate atribuiu a esse áudio os pesos `60%`, `25%` e `15%`. O escore sai de `0,80 × 0,60 + 0,30 × 0,25 + 0,60 × 0,15 = 0,645`. Com pesos iguais, o escore seria cerca de `0,567`. Os números são inventados para mostrar como o gate muda a influência de cada especialista. Durante o treino, ele aprende esses pesos a partir dos rótulos.

### Como o gate aprende

Na primeira versão, vamos congelar os especialistas e deixar apenas o gate ajustar seus pesos internos. Para cada gravação, ele pode receber os vetores produzidos pelas redes e gerar um número para cada especialista. A função *softmax* transforma esses números em pesos positivos que somam 1. A perda da decisão conjunta indica como ajustar a rede de pesos. Com Top-k, conservamos os k maiores pesos e os normalizamos de novo.

Um gate pode aprender um atalho e escolher quase sempre o mesmo especialista. Para investigar essa **concentração**, podemos calcular o peso médio de cada especialista, contar quantas vezes cada um recebeu o maior peso e separar os resultados por condição. Uma média uniforme pode esconder escolhas muito concentradas por gravação. Examine também os pesos individuais.

Se o gate precisar dos vetores de todos os especialistas, escolher Top-k depois de executar as redes reduz o número de escores combinados, mas o custo de calcular todos os vetores já foi pago.

## Como comparar as fusões com o mesmo áudio

Exemplo fictício com os escores de ataque 0,80, 0,30 e 0,60 do diagrama. Usando um limiar didático de 0,60 inclusivo, os votos são 1, 0 e 1.

| Estratégia | Conta | Decisão neste exemplo |
| --- | --- | --- |
| Majority Voting | 2 de 3 votos em ataque | Replay |
| Soft Voting | (0,80 + 0,30 + 0,60) / 3 = 0,567, aproximadamente | Genuíno |
| Weighted Voting de votos binários | Com pesos de 0,60, 0,25 e 0,15, a soma dos votos em ataque é 0,75. | Replay pelo critério de maioria ponderada acima de 0,50. |
| Fusão de escores com pesos | O cálculo anterior produziu 0,645. | Replay pelo limiar de 0,60. |

Na **votação majoritária**, o resultado final é binário a um limiar fixo. Para EER e AUC, guardar a fração de votos em ataque, que oferece apenas quatro valores possíveis com três redes (0, 1/3, 2/3 e 1). Declarar os empates de escore e o procedimento de cálculo. A curva desse escore discreto corresponde a variar o corte na fração de votos. Reportar também os dois erros da decisão majoritária fixa. Para a votação ponderada, registrar se ponderamos votos binários ou saídas contínuas.

Na P4, um gate estático pode repetir a fusão de escores ponderados da P3. Um gate dinâmico pode produzir a mesma conta para a primeira gravação e pesos diferentes para a seguinte. Se os escores das redes estiverem em escalas diferentes, definir uma calibração comum em 2019 antes de comparar as médias.

## Como medir os erros

Adotamos aqui a convenção didática de escore alto para replay. Com limiar de 0,60, um escore de 0,60 ou maior indica ataque.

| Verdade do protocolo | Aceitou como genuína | Bloqueou como ataque |
| --- | --- | --- |
| Genuína | Decisão correta | Rejeição indevida |
| Replay | Ataque aceito | Decisão correta |

**Exemplo fictício com 100 genuínos e 900 ataques.** Bloqueamos 10 genuínos e deixamos passar 90 ataques. A taxa de rejeição indevida é `10/100 = 10%` e a taxa de aceitação de ataques é `90/900 = 10%`. As taxas coincidem, embora os números absolutos de erros sejam diferentes. Neste exemplo o ponto de erro igual corresponde a 10%.

- **EER** (*Equal Error Rate*): variamos o limiar e procuramos o ponto em que as duas taxas se igualam ou mais se aproximam segundo a implementação. Quanto menor, melhor. O limiar que produz o EER do teste serve para descrever a curva. Para simular uma decisão em produção, fixe um limiar em desenvolvimento e meça separadamente os dois erros no teste.
- **AUC-ROC**: mede a capacidade de ordenar um ataque acima de uma tentativa genuína, quando valores altos significam ataque. Uma ordenação perfeita dá 1 e uma ordenação aleatória tem valor esperado de 0,5. A AUC resume a curva em vários limiares. Dois modelos com AUC parecida podem diferir na região que importa para a aplicação.
- **min t-DCF**: estima o menor custo normalizado do conjunto formado pela contramedida e pelo verificador de locutor, considerando os custos e as probabilidades do protocolo. Use os escores ASV correspondentes ou os coeficientes oficiais disponíveis. Apenas os rótulos CM do CSV são insuficientes para reconstruir todos os termos. [Pacote oficial de avaliação](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

**Atenção ao sentido do escore.** O projeto usa `spoof = 1`. O avaliador oficial espera valores maiores para fala genuína. Se a saída for uma probabilidade de replay `p`, exporte `1 - p` para essa convenção. Se for um logit orientado a ataque, negue o logit. Confira com dois exemplos de classes conhecidas e use o formato de ID e escore exigido pela ferramenta. [Implementação das métricas](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/eval_metrics.py)

### Como ler uma tabela de resultados

Suponha EER de 6% em condições vistas e 11% em condições reservadas. A degradação é **5 pontos percentuais**. Outro modelo com 8% e 10% tem diferença de 2 pontos e menor erro nas inéditas, embora perca nas vistas. Precisamos apresentar os dois valores. Uma diferença pequena também pode ocorrer quando o modelo é ruim em ambos os grupos.

O **EER agregado** usa todos os escores juntos. A **média dos EERs por condição** calcula primeiro um EER em cada condição e dá o mesmo peso a cada uma. O EER permite um ponto de cruzamento diferente por condição, por isso os dois cálculos podem divergir. Compare também o pior caso, o número de exemplos por grupo e a variação entre sementes.

[Voltar ao índice](README.md) · [Próximo capítulo: plano experimental](07-plano-experimental.md)
