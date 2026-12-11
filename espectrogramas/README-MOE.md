# Do primeiro espectrograma ao MoE no ASVspoof PA

Este guia parte de uma pergunta simples. **O microfone captou uma pessoa falando naquele momento ou captou um aparelho reproduzindo uma gravação?** O objetivo do projeto é usar o áudio para distinguir essas duas situações.

## 1. O que é PA?

PA vem de *Physical Access*, ou acesso físico. Imagine alguém dizendo «bom dia» perto de um microfone. Isso é um exemplo de `bonafide`. Agora imagine alguém tocando uma gravação desse mesmo «bom dia» em uma caixa de som diante do microfone. Isso é um exemplo de `spoof` por **replay**. A voz original pode ser humana nos dois casos. O que muda é como o som chegou ao microfone. [Descrição oficial do PA 2021](https://zenodo.org/records/4834716)

No projeto, você vai encontrar três nomes de base. `2019-pa` é o PA simulado de 2019, que fornece treino e desenvolvimento para o protocolo original. `2019-pa-real` é a extensão de 2019 com gravações e replays feitos em três laboratórios. `2021-pa` é a base de avaliação de 2021, que inclui gravações em salas reais. As tabelas oficiais, chamadas de **protocolos** ou **chaves**, dizem qual é o rótulo de cada áudio. É por isso que as imagens guardam o mesmo nome do FLAC. [PA Real 2019](https://www.asvspoof.org/index2019.html) · [Pacote de avaliação de 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

## 2. O que o código já faz?

Um FLAC armazena o sinal sonoro. O **espectrograma** é uma imagem que mostra como o conteúdo do sinal muda ao longo do tempo. A horizontal representa o tempo. A vertical representa a frequência, dos sons mais graves embaixo aos mais agudos em cima. Nos mapas de potência, cores mais claras indicam mais energia naquela região da imagem. A STFT calcula isso olhando para pequenos trechos consecutivos do áudio. Cada trecho é chamado de **janela** e produz uma coluna. A escala logarítmica deixa energia forte e fraca visíveis na mesma imagem.

O conversor gera sete mapas a partir de cada FLAC. Você pode imaginar os mapas como sete maneiras de observar o mesmo «bom dia».

| Mapa | Como ler |
| --- | --- |
| `stft` | Mostra a energia ao longo de toda a faixa de frequência analisada. É a primeira imagem que eu usaria para treinar. |
| `stft_alta` | Mostra só a faixa de 4 a 8 kHz da STFT. Serve para testar se os detalhes mais agudos ajudam a detectar replay. |
| `logmel` | Agrupa as frequências em bandas Mel, uma escala relacionada à percepção humana, com mais detalhe nas frequências baixas. |
| `cqt` | Organiza as frequências musicalmente por oitavas, com janelas mais longas nas frequências baixas e mais curtas nas altas. |
| `multitaper` | Faz quatro medições de potência em cada trecho, com janelas de formatos diferentes, e calcula a média. |
| `lpc` | Estima o contorno geral do espectro. Ajuda a enxergar quais regiões estão mais fortes mesmo quando há muitos picos finos. |
| `group_delay` | Usa a **fase**, que descreve a posição da onda no seu ciclo. O atraso de grupo mede como a fase muda entre frequências. É uma maneira de procurar efeitos de propagação além da energia. |

O script de hoje termina com a gravação dessas imagens. O próximo componente do projeto é um **classificador**, que aprende a associar imagens e rótulos e dá um escore de suspeita de replay para um áudio novo. Os comandos e os parâmetros de cada mapa estão no [README do conversor](README.md).

## 3. O que é um MoE?

MoE significa *Mixture of Experts*, ou mistura de especialistas. Aqui, cada especialista seria um classificador olhando para um mapa diferente do **mesmo áudio**. Um poderia usar a STFT inteira, outro a faixa alta e outro o atraso de grupo. Todos estimam se aquele áudio parece replay.

A **fusão** junta os escores. Na fusão mais simples, os três especialistas têm o mesmo peso para qualquer áudio. No MoE, uma rede pequena chamada **gate** olha para o áudio por meio das informações dos especialistas e calcula pesos que podem mudar de uma gravação para outra. Uma maneira simples de começar é rodar os três especialistas em todo áudio e multiplicar seus escores pelos pesos do gate. [Artigo original sobre mistura de especialistas](https://people.eecs.berkeley.edu/~jordan/papers/mixtures-of-experts.pdf)

```mermaid
flowchart TD
    Audio[Um áudio FLAC] --> Mapas[Três espectrogramas do mesmo áudio]
    Mapas --> Especialistas[Três especialistas calculam escores]
    Especialistas --> Gate[Gate calcula os pesos para este áudio]
    Especialistas --> Resultado[Combinação dos escores]
    Gate --> Resultado
    Resultado --> Escore[Escore final de replay]
```

Imagine que os três especialistas deram os escores `0,80`, `0,30` e `0,60`. Digamos que o gate atribuiu a esse áudio os pesos `60%`, `25%` e `15%`. O escore sai de `0,80 × 0,60 + 0,30 × 0,25 + 0,60 × 0,15 = 0,645`. Com pesos iguais, o escore seria cerca de `0,567`. Os números são inventados para mostrar como o gate muda a influência de cada especialista. Durante o treino, ele aprende esses pesos a partir dos rótulos.

## 4. O que os outros trabalhos fizeram?

**Log-Mel com forma de onda e autoatenção.** Huang e Pun usam um ramo com Log-Mel e outro que aprende características diretamente da sequência de amostras do áudio, chamada **forma de onda**. Juntos, esses ramos formam uma representação híbrida. A **autoatenção** é uma maneira de a rede relacionar as partes dessa representação e dar pesos diferentes a elas antes da decisão. O sistema completo reportou **9,67% de EER no PA 2021**, com ajuste de parâmetros no subconjunto `progress`. A ideia que interessa aqui é testar se duas maneiras de observar o áudio dão pistas complementares. [Huang e Pun, tabela VII](https://arxiv.org/pdf/2401.05614)

**CMR e VAE-CMR.** O **canal** é o caminho que o som percorre pela sala e pelos aparelhos. Ao ouvir a mesma gravação no celular e numa caixa de som, você pode perceber que um deles realça mais os graves ou deixa a voz abafada. CMR significa *Channel Magnitude Response*, ou resposta em magnitude do canal. Nesse caso, o objetivo é estimar quais frequências o caminho do som realçou ou atenuou.

No estudo de Bekiryazıcı et al., uma rede chamada **VAE** aprende com exemplos de fala limpa e versões distorcidas dessa fala. Para um novo áudio, ela recebe o espectrograma gravado e estima como seria seu espectrograma limpo. A diferença entre o observado e o estimado vira outro mapa. Esse mapa é uma estimativa das marcas do canal e pode incluir erros da reconstrução. O classificador do artigo, alimentado por esse mapa, reportou **17,95% de EER no PA 2021**. No nosso MoE, um especialista poderia receber esse mapa e produzir um escore junto dos demais. [Bekiryazıcı et al.](https://doi.org/10.1109/ACCESS.2026.3708257)

## 5. O que eu faria primeiro neste projeto?

**Começaria com um modelo só, usando `stft`.** Ele vira a nossa referência para saber se as próximas etapas melhoraram a detecção. Depois, usaria a mesma arquitetura e o mesmo treino para `stft_alta` e `group_delay`. São três entradas que o projeto já gera e que representam energia geral, detalhe nas frequências altas e informação de fase.

1. **Meça cada especialista sozinho.** Descubra qual entrada funciona melhor em cada uma das duas bases reais.
2. **Faça a média dos escores dos três.** Isso testa se combinar as entradas ajuda com pesos iguais.
3. **Treine o gate do MoE.** Comece com os mesmos especialistas já treinados e deixe só o gate aprender. Assim dá para comparar pesos aprendidos por áudio com a média, usando os mesmos especialistas.
4. **Experimente CMR depois.** Com o MoE funcionando, compare o mesmo sistema com e sem um especialista alimentado pelo mapa CMR. Isso mede se as pistas de canal ajudam no seu experimento.

**Treino, desenvolvimento e teste.** Durante o treino, o modelo vê exemplos rotulados e aprende. No desenvolvimento, você escolhe configurações, como a largura do gate. No teste, você mede como a configuração já escolhida se sai em exemplos novos. Para estudar a transferência do simulado para o real, treine e ajuste no `train` e no `dev` do PA 2019 simulado, respectivamente, e reporte PA Real 2019 e PA 2021 separadamente. Se você preferir treinar em PA Real 2019, faça uma divisão explícita desse conjunto sem repetir locutores entre treino e teste e mantenha o PA 2021 como avaliação externa. [Plano e análise do ASVspoof 2021](https://arxiv.org/html/2210.02437#S2) · [Chaves e scripts oficiais](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

**Como saber se melhorou.** EER é a taxa de erro no ponto em que aceitar replays e rejeitar falas genuínas acontecem na mesma proporção em suas respectivas classes. Se nesse ponto o sistema deixa passar 10 de cada 100 replays e rejeita 10 de cada 100 falas genuínas, o EER é 10%. Quanto menor, melhor. O PA 2021 também usa **min t-DCF**, que calcula o menor custo dos erros do detector junto de um sistema de verificação de locutor ao variar o limite de decisão. Compare as métricas usando os mesmos áudios, rótulos e subconjuntos. [Análise oficial do ASVspoof 2021](https://arxiv.org/html/2210.02437) · [Scripts oficiais](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)
