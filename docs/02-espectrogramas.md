# 02 · Sete maneiras de observar a mesma gravação

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

## Como ler o primeiro mapa

![STFT do replay PA_E_1000001](exemplos/PA_E_1000001_stft.png)

Leia da esquerda para a direita, acompanhando o tempo. Na imagem, suba para procurar frequências mais altas. Na STFT, as áreas claras concentram mais potência relativa. Uma linha horizontal pode indicar energia persistente em uma frequência. Uma faixa vertical pode indicar uma mudança rápida em muitas frequências. Nenhuma dessas formas, sozinha, demonstra um ataque.

**Experimento mental.** Imagine um tom de 1 kHz e outro de 6 kHz tocando ao mesmo tempo. A STFT completa tem espaço para mostrar os dois. Na banda de 4 a 8 kHz, só o segundo está dentro da faixa. Se uma gravação perdeu os agudos ao passar por um aparelho, a diferença entre esses mapas pode ser informativa. Precisamos comparar as classes em condições controladas para saber se a pista se repete.

## Da amostra ao pixel

1. **Amostragem.** O conversor trabalha em mono a 16.000 amostras por segundo. A frequência de Nyquist é 8.000 Hz, metade dessa taxa.
2. **Janela.** A STFT examina 800 amostras de cada vez. Dividindo 800 por 16.000, chegamos a 50 ms. A janela Hamming reduz o peso das extremidades de cada trecho.
3. **Passo.** Avançamos 320 amostras (20 ms) a cada medida. Duas janelas vizinhas compartilham 480 amostras. Esse compartilhamento ajuda a acompanhar mudanças entre quadros.
4. **FFT.** A transformada de Fourier separa o trecho em componentes de frequência. Com FFT de 2.048 pontos há 1.025 posições de frequência de 0 a 8 kHz, espaçadas de 7,8125 Hz. Aumentar os pontos da FFT adensa a grade. A capacidade de separar tons próximos depende também da janela.
5. **Potência.** Cada coeficiente complexo tem magnitude e fase. O quadrado da magnitude dá a potência usada na STFT. Para facilitar a leitura, o conversor expressa a potência em relação ao maior valor daquela gravação.
6. **Armazenamento.** O programa quantiza o mapa em 256 níveis e ajusta a matriz para 224 × 224 na configuração usada no projeto. A imagem colorida é uma visualização da matriz.

Por exemplo, com 2 segundos de áudio a STFT calcula `1 + 32000 // 320 = 101` quadros. A matriz nativa tem **1.025 linhas × 101 colunas**. A matriz salva tem **224 × 224**. O mesmo formato final também acomoda falas mais longas. Por isso uma coluna do arquivo final pode corresponder a durações diferentes em dois áudios. [Definição da STFT no Librosa](https://librosa.org/doc/0.11.0/generated/librosa.stft.html) · [Implementação](../espectrogramas/representacoes.py)

### O que perdemos ao salvar em 224 × 224?

O conversor usa **vizinho mais próximo**. Para montar cada pixel, ele escolhe uma posição da matriz original. Na STFT, 224 das 1.025 linhas de frequência entram no resultado. Uma faixa estreita que caia entre as linhas escolhidas pode desaparecer. No exemplo de dois segundos, as 101 colunas são ampliadas para 224 por repetição. Numa gravação com mais de 224 quadros, o programa também descarta colunas.

Vamos usar as matrizes atuais como referência da P1. Para a apresentação, registre o tamanho final, a escala de 8 bits e o redimensionamento. Se quisermos investigar o efeito da resolução, podemos separar uma amostra de treino de 2019, calcular outra versão a partir dos mesmos FLACs em uma pasta nova e comparar os mapas. Ampliar um NPZ pronto só repete os valores disponíveis. [Código de quantização e redimensionamento](../espectrogramas/main.py)

## Galeria comentada

Todas as imagens foram geradas do mesmo áudio `PA_E_1000001.flac`, rotulado como `spoof` no protocolo oficial do ASVspoof 2021 PA. Os arquivos têm a resolução padrão de 224 × 224, com a paleta `magma`, sem eixos ou margens.

Fonte do áudio e atribuição ao consórcio ASVspoof. [ASVspoof 2021 Physical Access Database](https://doi.org/10.5281/zenodo.4834716)

Todos os perfis usam mono a 16 kHz. A CQT usa centros até aproximadamente 7,55 kHz e os demais mapas chegam a 8 kHz. Para os mapas de potência, o pico do mapa inteiro define 0 dB e a faixa de −80 a 0 dB ocupa 256 níveis da paleta `magma`. Essa referência conserva o contraste relativo e descarta diferenças de nível absoluto entre áudios. Na STFT de banda alta, o pico da banda inteira continua sendo a referência. O atraso de grupo usa escala assinada limitada à meia janela. O tempo corre da esquerda para a direita e as baixas frequências ficam embaixo.

O conversor usa a duração inteira do áudio, incluindo pausas e extremidades. A resolução fixa reamostra o mapa por vizinho mais próximo, o que pode descartar detalhes finos, especialmente com FFT 2048. Para preservar uma coluna por quadro e uma linha por banda ou bin de frequência, use `--nativo`. [Análise oficial da influência dos trechos sem fala](https://arxiv.org/html/2210.02437#S4.SS1)

## O que muda entre as sete imagens?

As fichas abaixo seguem [o cálculo do projeto](../espectrogramas/representacoes.py). Trate cada pergunta como uma hipótese. Para saber se um mapa é útil, precisamos medir os erros do classificador em muitos áudios.

### STFT · `stft`

A figura no início do capítulo é a referência de banda inteira. O eixo vertical tem passos uniformes em hertz. O cálculo considera cada quadro em separado e registra a potência. Serve para perguntar se a distribuição de energia ao longo do tempo já permite distinguir as duas classes.

### STFT de banda alta · `stft_alta`

![Banda alta de 4 a 8 kHz](exemplos/PA_E_1000001_stft_alta.png)

O corte começa no índice `4000 × 2048 / 16000 = 512`, contando de zero. Sobram 513 linhas antes do redimensionamento. A referência de potência é a da STFT completa. Se a banda alta for fraca, a imagem pode ficar escura. Compare com a metade superior da STFT. Como o recorte também ocupa 224 linhas, a comparação envolve tanto a seleção da banda quanto a escala vertical final.

### Multitaper · `multitaper`

![Potência média com quatro janelas](exemplos/PA_E_1000001_multitaper.png)

No mesmo instante, aplicamos quatro janelas DPSS, cada uma dando pesos diferentes às amostras. Calculamos quatro potências e tiramos a média **antes** do logaritmo. Usamos 50 ms de janela, 20 ms de passo, FFT 2.048 e `NW=2,5`, parâmetro que controla a concentração da janela em frequência. Compare as manchas finas com a STFT. Queremos saber se uma estimativa menos variável preserva pistas repetíveis ou suaviza detalhes úteis. [Janelas DPSS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.dpss.html)

### Predição linear · `lpc`

![Envoltória da potência por predição linear](exemplos/PA_E_1000001_lpc.png)

O modelo LPC tenta estimar uma amostra a partir das 20 anteriores. Quando a previsão falha, sobra um resíduo. O código usa os coeficientes estimados por Burg e a potência do resíduo para traçar uma curva suave, a envoltória espectral. Janelas Hann de 32 ms, passo de 10 ms e FFT 1.024. Observe a forma geral das regiões realçadas. Uma mudança nesse contorno pode refletir o canal ou a própria articulação da fala. [LPC no Librosa](https://librosa.org/doc/0.11.0/generated/librosa.lpc.html)

### Atraso de grupo · `group_delay`

![Mapa de atraso de grupo](exemplos/PA_E_1000001_group_delay.png)

A fase registra em que ponto do ciclo está cada componente. O atraso de grupo descreve como essa fase varia com a frequência. O código usa uma STFT comum e outra ponderada pela posição da amostra na janela. Estabiliza a divisão por potências muito pequenas, limita o resultado a ±400 amostras e leva o zero para perto do nível 128. **Claro e escuro aqui indicam valores com sinais e magnitudes diferentes.** Seria um erro ler o brilho como volume ou inferir diretamente a distância de uma sala por um pixel.

### Log-Mel · `logmel`

![Potência em 40 bandas Mel](exemplos/PA_E_1000001_logmel.png)

A STFT de janela Hann de 64 ms, FFT 1.024 e passo de 8 ms produz potências em frequências lineares. Um banco de filtros as reúne em 40 bandas Mel no padrão Slaney, depois aplicamos o logaritmo. As bandas cobrem intervalos diferentes de frequência. O agrupamento reduz o detalhamento dos picos e pode ressaltar padrões mais amplos. Ampliar 40 linhas para 224 repete informação. [Banco Mel](https://librosa.org/doc/0.11.0/generated/librosa.filters.mel.html)

### Q constante · `cqt`

![Potência da transformada de Q constante](exemplos/PA_E_1000001_cqt.png)

Uma oitava corresponde a dobrar uma frequência. Saindo de 62,5 Hz, avançar 12 bandas leva a 125 Hz, e mais 12 levam a 250 Hz. A CQT usa 84 bandas em sete oitavas e passo de 8 ms. Janelas mais longas nos graves ajudam a distinguir frequências próximas, enquanto as mais curtas nos agudos localizam mudanças rápidas. Duas linhas separadas por uma mesma distância vertical correspondem a uma razão de frequências. [Transformada de Q constante](https://librosa.org/doc/0.11.0/generated/librosa.cqt.html)

## O que a quantização faz

Para potência positiva de pico `Pmax`, calculamos `dB = 10 × log10(max(P / Pmax, 10⁻⁸))`. Depois, `(dB + 80) / 80` leva o valor ao intervalo de 0 a 1. Multiplicamos por 255 e arredondamos. Uma região com 1% da potência de pico vale −20 dB e fica perto de 191. Um mapa inteiro de potência zero recebe zeros. No atraso de grupo a normalização é diferente, como explicado acima.

O NPZ contém os números. O PNG usa a paleta de cores para o olho humano. No NPZ, a primeira linha corresponde às frequências mais baixas. Ao desenhar a imagem ou preparar o tensor, invertemos a ordem das linhas uma vez. Nenhuma etapa recupera os detalhes descartados pelo redimensionamento ou a forma de onda original.

**Teste para você:** por que uma STFT de banda alta e uma CQT do mesmo áudio podem mostrar faixas em alturas diferentes? Confira qual intervalo de frequências cada mapa cobre e como ele distribui suas linhas. [Parâmetros e referências dos artigos](08-literatura.md) · [Próximo capítulo: geração](03-conversao.md)
