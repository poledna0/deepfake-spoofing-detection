# 08 · O que aprendemos com a literatura

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

Ao ler um artigo, anote a base de treino, os dados usados para ajuste, a parte exata do teste, a entrada, a arquitetura e a métrica. Uma redução do erro pode ter mais de uma explicação quando vários desses itens mudam juntos.

**Exemplo de leitura.** Na primeira linha da tabela, mantenha o sistema fixo e acompanhe o erro em três avaliações. Por que o desempenho muda tanto? Essa observação motiva o teste de transferência. Para descobrir se a especialização ajuda, precisamos comparar os nossos modelos nos mesmos áudios, sob o mesmo protocolo.

Antes de ler os números, veja [como o EER é calculado](06-modelos-e-metricas.md#como-medir-os-erros). O quadro abaixo reúne resultados de outros autores. Os artigos motivam a comparação, e cada valor permanece associado ao protocolo em que foi medido.

## Resultados publicados em PA

| Estudo | Resultado publicado | Condições |
| --- | --- | --- |
| Sánchez et al., 2024 | O mesmo sistema STFT-LCNN, com treino em PA 2019 simulado, obteve EER de 3,03% no PA 2019 simulado, 30,12% no PA Real 2019 e 44,06% no PA 2021. | Configuração sem aumento de dados. Na avaliação de PA Real 2019, o uso de respostas impulsivas de salas no treino reduziu o EER a 26,67%. [IberSPEECH 2024](https://www.isca-archive.org/iberspeech_2024/sanchez24_iberspeech.pdf) |
| Huang e Pun, 2025 | O sistema híbrido obteve EER de 8,95% no PA Real 2019 e 9,67% no PA 2021, com min t-DCF de 0,3025 e 0,4376, respectivamente. | O sistema combina Log-Mel, uma representação aprendida do áudio e autoatenção. Na avaliação PA 2021, os hiperparâmetros foram ajustados no subconjunto `progress`. [Artigo publicado](https://doi.org/10.1111/exsy.70054) · [Tabelas VI e VII](https://arxiv.org/pdf/2401.05614) |
| Bekiryazıcı et al., 2026 | A estimativa de resposta de canal por VAE e SE-Res2Net50 obteve EER de 17,95% e min t-DCF de 0,5698 no PA 2021. A STFT logarítmica com o mesmo classificador obteve EER de 35,06%. | O estimador aprende a reconstruir um espectro de fala limpa. Na fusão de escores, o EER chegou a 17,83% com o ajuste da fusão feito em PA 2019 `dev`. [IEEE Access](https://doi.org/10.1109/ACCESS.2026.3708257) |

Os resultados medem sistemas completos. Os experimentos variam em dados de ajuste, arquitetura e pré-processamento. No escopo atual, os sete mapas são extraídos de cada FLAC individualmente. Os métodos de resposta de canal publicados em 2026 combinam estimadores espectrais ou um VAE com um modelo de referência para fala limpa. [Estimativa espectral e CMR](https://doi.org/10.1016/j.csl.2025.101906) · [VAE-CMR](https://doi.org/10.1109/ACCESS.2026.3708257)

## Representações selecionadas

Os três perfis PA compartilham os mesmos parâmetros para permitir a comparação entre bases. A seleção prioriza evidências do PA Real 2019 e do PA 2021 e inclui dois estimadores espectrais reavaliados em 2026 que podem ser calculados sem treino. A ordem da tabela é uma ordem de investigação.

| Tipo | Parâmetros deste código | Evidência no ASVspoof |
| --- | --- | --- |
| `stft` | Log da potência da STFT com FFT 2048, Hamming de 50 ms e passo de 20 ms. | Referência de banda inteira. O primeiro colocado do desafio PA 2021 usou espectrogramas logarítmicos e obteve EER de 24,25% e min t-DCF de 0,6824. [Liu et al., 2023](https://arxiv.org/html/2210.02437) |
| `stft_alta` | Recorte de 4–8 kHz da STFT, com a mesma referência em dB da banda inteira. | No PA 2021, Lu et al. reportaram EER de 35,77% com 4–8 kHz e 40,25% com banda inteira. A comparação deste projeto usa o recorte fixo. O método de treino e teste em bandas cruzadas é outra configuração do artigo. [Lu et al., 2022, tabela 1](https://www.isca-archive.org/odyssey_2022/lu22_odyssey.pdf) |
| `multitaper` | Média de quatro espectros de potência por quadro, com janelas DPSS periódicas de 50 ms, `NW=2,5`, FFT 2048 e passo de 20 ms. | O estudo de 2026 avaliou multitaper como estimador para CMR em diferentes bases de replay. Aqui, o mapa contém a potência estimada diretamente do áudio. [Bekiryazıcı et al., 2026](https://doi.org/10.1016/j.csl.2025.101906) · [DPSS no SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.dpss.html) |
| `lpc` | Envoltória logarítmica da potência por predição linear de ordem 20 usando Burg, Hann de 32 ms, passo de 10 ms e FFT 1024. Considera a potência do erro de predição por quadro. | O estudo de 2026 obteve EER de 1,34% no PA 2019 simulado combinando predição linear com LFCC-CMR. Esse valor corresponde ao sistema completo do artigo. A saída deste projeto é a envoltória espectral. [Bekiryazıcı et al., 2026](https://doi.org/10.1016/j.csl.2025.101906) · [LPC no Librosa](https://librosa.org/doc/0.11.0/generated/librosa.lpc.html) |
| `group_delay` | Atraso de grupo com duas STFTs, uma ponderada pela posição na janela. A divisão é estabilizada em bins de baixa energia. | Cai et al. reportaram EER de 1,08% no PA 2019 simulado com atraso de grupo e aumento de dados. No PA 2021, Yoon e Yu incluíram atraso de grupo na fusão que obteve EER de 29,55%. [Cai et al., 2019](https://www.isca-archive.org/interspeech_2019/cai19_interspeech.pdf) · [Yoon e Yu, 2021](https://www.isca-archive.org/asvspoof_2021/yoon21_asvspoof.pdf) |
| `logmel` | 40 bandas Mel Slaney, FFT 1024, Hann de 64 ms e passo de 8 ms. | A STC usou 40 bandas em vários sistemas da fusão de PA 2021. Huang e Pun também usaram espectrogramas Mel em um dos ramos do sistema híbrido. [Tomilov et al., 2021](https://www.isca-archive.org/asvspoof_2021/tomilov21_asvspoof.pdf) · [Huang e Pun, 2025](https://doi.org/10.1111/exsy.70054) |
| `cqt` | Log da potência da transformada de Q constante, 84 bandas em sete oitavas, 12 por oitava, primeiro centro em 62,5 Hz e passo de 8 ms. | O CQT-LCNN de Das obteve EER de 31,82% em PA 2021. No PA Real 2019, Huang e Pun reportaram EER de 25,14% com a implementação CQT-LCNN usada na comparação. [Das, 2021](https://www.isca-archive.org/asvspoof_2021/das21_asvspoof.pdf) · [Huang e Pun, tabela VI](https://arxiv.org/pdf/2401.05614) |

Os parâmetros da tabela são os que implementamos. A coluna de evidência descreve o que os autores investigaram nos próprios sistemas. Você pode comparar as implementações com as [imagens comentadas da mesma gravação](02-espectrogramas.md).

## Duas ideias para discutir com o orientador

**Log-Mel com forma de onda e autoatenção.** Huang e Pun usam um ramo com Log-Mel e outro que aprende características diretamente da sequência de amostras do áudio, chamada **forma de onda**. Juntos, esses ramos formam uma representação híbrida. A **autoatenção** é uma maneira de a rede relacionar as partes dessa representação e dar pesos diferentes a elas antes da decisão. O sistema completo reportou **9,67% de EER no PA 2021**, com ajuste de parâmetros no subconjunto `progress`. A ideia que interessa aqui é testar se duas maneiras de observar o áudio dão pistas complementares. [Huang e Pun, tabela VII](https://arxiv.org/pdf/2401.05614)

**CMR e VAE-CMR.** O **canal** é o caminho que o som percorre pela sala e pelos aparelhos. Ao ouvir a mesma gravação no celular e numa caixa de som, você pode perceber que um deles realça mais os graves ou deixa a voz abafada. CMR significa *Channel Magnitude Response*, ou resposta em magnitude do canal. Nesse caso, o objetivo é estimar quais frequências o caminho do som realçou ou atenuou.

No estudo de Bekiryazıcı et al., uma rede chamada **VAE** aprende com exemplos de fala limpa e versões distorcidas dessa fala. Para um novo áudio, ela recebe o espectrograma gravado e estima como seria seu espectrograma limpo. A diferença entre o observado e o estimado vira outro mapa. Esse mapa é uma estimativa das marcas do canal e pode incluir erros da reconstrução. O classificador do artigo, alimentado por esse mapa, reportou **17,95% de EER no PA 2021**. No nosso MoE, um especialista poderia receber esse mapa e produzir um escore junto dos demais. [Bekiryazıcı et al.](https://doi.org/10.1109/ACCESS.2026.3708257)

### Qual parte vamos testar por conta própria?

Na figura 2 do [trabalho de Huang e Pun](https://arxiv.org/pdf/2401.05614), a rede extrai características do sinal, concatena essas características com a representação Mel e aplica autoatenção. A adaptação proposta para este projeto usa o mesmo trecho de onda e Log-Mel, alinhamento temporal e quatro comparações controladas. A referência sem atenção é necessária para atribuir um eventual ganho ao mecanismo de atenção. A decisão sobre seu uso nos especialistas será feita com 2019. [Como isso funcionaria em um áudio](06-modelos-e-metricas.md#representação-híbrida)

## Como transformar leitura em experimento

| Observação da literatura | Experimento que podemos fazer | Limitação que precisa aparecer no slide |
| --- | --- | --- |
| A diferença entre simulado e real pode ser grande. | Fixar o classificador e comparar as avaliações com o modelo já escolhido. | Trocar de base muda também dispositivos, gravações, condições e protocolo. |
| A banda alta foi útil em uma comparação publicada. | Usar os mesmos IDs e a mesma arquitetura com STFT completa e STFT alta. | Uma vantagem pode depender da resolução ou do equipamento. |
| Um sistema híbrido conseguiu bom desempenho em PA 2021. | Comparar os dois ramos separados, a concatenação e a autoatenção. | As diferenças no uso de `progress` afetam a comparação direta. |
| Uma estimativa de canal pode ajudar o detector. | Testar CMR em um experimento adicional com os dados adequados. | O LPC ou o multitaper calculado diretamente sobre o FLAC ainda contém informação da fala. |

### Como citar um número na apresentação

Use a ordem **autor → sistema → base → métrica → condição de ajuste**. Por exemplo: “Huang e Pun reportaram 9,67% de EER com o modelo híbrido no PA 2021 e usaram o subconjunto progress para ajustar os hiperparâmetros.” Depois explique o que muda no projeto. Em nossa proposta, as decisões de ajuste serão tomadas em 2019. O número do artigo dá contexto à hipótese de complementaridade. O desempenho da nossa implementação permanece em aberto. [Artigo, seção de experimentos e tabela VII](https://arxiv.org/pdf/2401.05614)

## Fontes para voltar ao original

- Para desenhar o ataque em um slide, consulte as figuras 1 e 2 da [descrição de PA 2019](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=5).
- Para entender a mudança de base e as avaliações por condição, leia a [análise dos organizadores de 2021](https://arxiv.org/abs/2210.02437) e confira o [formato oficial de escores e rótulos](https://github.com/asvspoof-challenge/2021/tree/main/eval-package).
- Para explicar por que o peso de um especialista mudaria com o áudio, consulte a [proposta de mistura de especialistas](https://people.eecs.berkeley.edu/~jordan/papers/mixtures-of-experts.pdf) e refaça o [exemplo numérico](06-modelos-e-metricas.md).
- Para reproduzir a primeira rede, confira o [pré-processamento da ResNet50](https://keras.io/api/applications/resnet/) e o [guia de ajuste fino](https://keras.io/guides/transfer_learning/).

[Voltar ao índice](README.md) · [Ensaiar a apresentação](09-apresentacao.md)
