# Espectrogramas do ASVspoof

O conversor lê FLACs e gera sete representações tempo-frequência para o ASVspoof 2019 PA Real e o ASVspoof 2021 LA, DF e PA. Também aceita o PA 2019 usado no desafio original. A estrutura segue o projeto de referência, com uma pasta por representação, caminho relativo preservado e imagens sem eixos nem bordas. [Gerador em lote do projeto de referência](https://github.com/poledna0/ASVspoof-Spectrogram/blob/main/espectograma/main.py)

## Instalação e execução

Use Python 3.10 ou mais recente. A partir da raiz do repositório, instale as dependências em um ambiente virtual. Deixe `ffmpeg` disponível no `PATH` para processar FLACs que o SoundFile não consegue ler, como a amostra PA 2019 do projeto de referência.

```powershell
python -m venv .venv
```

No Windows, rode os comandos abaixo. No Linux, use `.venv/bin/python` em lugar de `.\.venv\Scripts\python.exe`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r espectrogramas/requirements.txt
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2019-pa-real --entrada "D:/ASVspoof/2019/PA_real" --saida espectrogramas/saida
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-la --entrada "D:/ASVspoof/2021/ASVspoof2021_LA_eval" --saida espectrogramas/saida
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-df --entrada "D:/ASVspoof/2021/ASVspoof2021_DF_eval" --saida espectrogramas/saida
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-pa --entrada "D:/ASVspoof/2021/ASVspoof2021_PA_eval" --saida espectrogramas/saida
```

Troque os caminhos de entrada pelos diretórios já extraídos. Em `2019-pa-real`, use a raiz dos áudios da extensão PA Real. Se também tiver o pacote `PA.zip` do desafio de 2019, use `--base 2019-pa` e aponte para a pasta que contém `ASVspoof2019_PA_train`, `ASVspoof2019_PA_dev` e `ASVspoof2019_PA_eval`. Para 2021, aponte para a pasta da trilha que contém os FLACs extraídos. A busca é recursiva. Também é possível passar um único FLAC em `--entrada` para testar.

| Opção | Efeito |
| --- | --- |
| `--tipos stft logmel` | Gera só as representações indicadas. Por padrão, gera as sete. |
| `--formato jpg` | Gera `.jpg` com qualidade 95 e sem subamostragem de cor. O padrão é `.png`, com compressão sem perdas. |
| `--tamanho 300 300` | Fixa largura e altura como no exemplo. O padrão mantém as dimensões da matriz, com largura variável conforme a duração. |
| `--trabalhadores 4` | Usa quatro processos. O padrão é um processo. |
| `--sobrescrever` | Refaz as imagens existentes. Use ao alterar parâmetros ou dimensões mantendo o mesmo caminho de saída. |

Cada imagem é gravada primeiro em um arquivo temporário e movida para o destino quando a gravação termina. Ao repetir o comando, o conversor pula as imagens já presentes e completa as que faltam. Ao final, informa quantas imagens gravou, quantas já existiam e quantas falhas encontrou. O código de saída é diferente de zero se houver falhas.

## Nomes e protocolos

A saída segue `<saida>/<tipo>/<base>/<caminho-relativo>`. Por exemplo, `ASVspoof2019_PA_train/flac/PA_T_0000001.flac`, relativo à raiz PA 2019, vira `espectrogramas/saida/stft/2019-pa/ASVspoof2019_PA_train/flac/PA_T_0000001.png`. As demais representações usam o mesmo nome individual. A pasta `espectrogramas/saida` é ignorada pelo Git.

Os protocolos oficiais continuam sendo a fonte dos rótulos, dos subconjuntos e dos identificadores. Se o protocolo traz apenas `PA_T_0000001`, acrescente `.png` ao montar o caminho da imagem. Se o carregador já monta o caminho relativo do FLAC, troque a raiz e use `with_suffix(".png")`. Para JPEG, use `.jpg`. Use os metadados entregues com o seu pacote, incluindo os da extensão PA Real quando você usar `2019-pa-real`. As subdivisões de avaliação do 2021 continuam definidas pelas chaves oficiais. [Base e protocolos de 2019](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45) · [Chaves e pacote de avaliação de 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

O PA 2019 do desafio usa replay simulado sob condições acústicas controladas. O PA Real 2019 é uma extensão distribuída separadamente com 2.700 áudios gravados e reproduzidos em três laboratórios. O PA 2021 também inclui replay capturado em salas reais, além de subconjuntos adicionais. No LA 2021, o canal telefônico ou VoIP modifica as gravações. No DF 2021, o foco é voz sintetizada ou convertida sob compressão de mídia. Em cada base, a mesma extração vale para `bonafide` e `spoof`. Uma voz humana reproduzida e gravada novamente pode ter rótulo `spoof` em PA. [PA Real 2019](https://www.asvspoof.org/index2019.html) · [Análise oficial do ASVspoof 2021](https://arxiv.org/html/2210.02437)

## Representações selecionadas

Os sete candidatos foram escolhidos pela evidência publicada em replay físico, fala sintetizada e fala comprimida. Cada resultado publicado combina representação, modelo, dados e, em vários casos, aumento de dados e fusão. Uma comparação direta destas imagens exige avaliar cada tipo com o mesmo modelo e as mesmas partições.

Os três perfis PA compartilham os mesmos parâmetros. O perfil `2019-pa-real` usa as janelas sugeridas pelos estudos de PA para preservar a comparação com os demais conjuntos de replay. Chettri et al. também usaram espectrogramas para avaliar a transferência entre o PA 2019 simulado e o PA Real. [Chettri et al., 2020](https://www.isca-archive.org/odyssey_2020/chettri20_odyssey.pdf)

| Tipo | Parâmetros deste código | Evidência no ASVspoof |
| --- | --- | --- |
| `stft` | Log da potência da STFT. PA usa FFT 2048, Hamming de 50 ms e passo de 20 ms. LA e DF usam FFT 1024, Hann de 25 ms e passo de 10 ms. | O primeiro colocado no PA 2021 usou espectrograma logarítmico e obteve min t-DCF de 0,6824 e EER de 24,25%. Jung et al. observaram vantagem de FFT 2048 sobre 512 no PA 2019. [Liu et al., 2023](https://arxiv.org/html/2210.02437) · [Jung et al., 2019](https://arxiv.org/abs/1904.10134) |
| `logmel` | 80 bandas Mel Slaney, FFT 1024, Hann de 32 ms e passo de 8 ms. | Mel-STFT aparece nos sistemas da STC para LA, PA e DF 2021. Os autores variaram o comprimento da janela e usaram até 80 bandas. [Tomilov et al., 2021](https://www.isca-archive.org/asvspoof_2021/tomilov21_asvspoof.pdf) |
| `cqt` | Log da potência da transformada de Q constante, 84 bandas em sete oitavas, 12 por oitava, primeiro centro em 62,5 Hz e passo de 8 ms. | A fusão com CQT-LCNN de Das atingiu EER de 18,30% no DF 2021. O artigo usou 84 bandas e traz resultados para as três trilhas. [Das, 2021](https://www.isca-archive.org/asvspoof_2021/das21_asvspoof.pdf) |
| `loglfb` | 60 filtros triangulares lineares de potência, FFT 1024, Hann de 30 ms, passo de 20 ms e sobreposição de 10 ms. | A submissão Pindrop usou 60 filtros lineares e obteve EER de 16,05% no DF 2021 com a fusão de seus sistemas. [Chen et al., 2021](https://www.isca-archive.org/asvspoof_2021/chen21b_asvspoof.pdf) |
| `group_delay` | Atraso de grupo calculado com duas STFTs, uma delas ponderada pela posição na janela. Usa o perfil de STFT da base e estabiliza a divisão nos bins de baixa energia. | O melhor sistema individual de Cai et al. com atraso de grupo e aumento de dados teve EER de 1,08% no PA 2019. Yoon e Yu também testaram atraso de grupo no PA 2021. [Cai et al., 2019](https://www.isca-archive.org/interspeech_2019/cai19_interspeech.pdf) · [Yoon e Yu, 2021](https://www.isca-archive.org/asvspoof_2021/yoon21_asvspoof.pdf) |
| `fase` | Ângulo da STFT entre −π e π, com posição neutra abaixo de −80 dB relativos ao pico de potência e paleta cíclica. Usa o perfil de STFT da base. | A segunda colocada no PA 2021 usou fase junto com representações de magnitude. Também há análise de magnitude e fase no PA 2019. [Liu et al., 2023](https://arxiv.org/html/2210.02437) · [Jung et al., 2019](https://arxiv.org/abs/1904.10134) |
| `vqt` | Log da potência da VQT do Librosa, 96 bandas, 16 por oitava, primeiro centro em 122 Hz, passo de 8 ms e largura variável via ERB (`gamma=None`). | A equipe T22 obteve EER de 19,22% no DF 2021 com a variante L-VQT de Li et al. A VQT deste projeto usa outra distribuição de frequências. [Liu et al., 2023](https://arxiv.org/html/2210.02437) · [Li et al., 2022](https://doi.org/10.1016/j.dsp.2021.103256) · [VQT do Librosa](https://librosa.org/doc/0.11.0/generated/librosa.vqt.html) |

Todos os perfis usam mono a 16 kHz. STFT, fase, atraso de grupo, Mel e banco linear usam uma banda de análise até 8 kHz. CQT e VQT usam centros aproximadamente até 7,55 kHz e 7,48 kHz, respectivamente. Para as representações de potência, o pico do próprio mapa define 0 dB, e a faixa de −80 a 0 dB é quantizada em 256 níveis da paleta `magma`. Essa referência conserva o contraste relativo e descarta diferenças de nível absoluto entre áudios. O atraso de grupo usa escala assinada limitada à meia janela, e a fase usa `twilight`. O tempo corre da esquerda para a direita e as baixas frequências ficam embaixo.

O conversor usa a duração inteira do áudio, incluindo pausas e extremidades. O tamanho nativo conserva uma coluna por quadro e uma linha por banda ou bin de frequência. `--tamanho` reamostra a imagem por vizinho mais próximo, o que pode descartar detalhes finos, especialmente no PA com FFT 2048. A geração cobre apenas as imagens. EER e min t-DCF dependem do treino e da avaliação posteriores com os protocolos oficiais. [Análise oficial da influência dos trechos sem fala](https://arxiv.org/html/2210.02437#S4.SS1)

## Verificação

A geração foi verificada no Windows com `PA_T_0000001.flac` do projeto de referência e com dois FLACs de cada uma das três trilhas oficiais de 2021. Foram conferidos os nomes, as dimensões e a integridade dos 49 PNGs, além de sete JPEGs de 300 × 300 da amostra de 2019. A execução com `2019-pa-real` foi verificada com o FLAC de referência. A validação com os áudios da extensão PA Real e a conversão integral das bases permanecem pendentes.
