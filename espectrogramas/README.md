# Espectrogramas para acesso físico no ASVspoof

O conversor lê FLACs e gera sete representações tempo-frequência para o ASVspoof 2019 PA Real e o ASVspoof 2021 PA. Também aceita o PA simulado de 2019, usado no desafio original. A estrutura segue o projeto de referência, com uma pasta por representação, caminho relativo preservado e imagens sem eixos nem bordas. [Gerador em lote do projeto de referência](https://github.com/poledna0/ASVspoof-Spectrogram/blob/main/espectograma/main.py)

Para começar pelos conceitos de replay, espectrograma, CMR e mistura de especialistas, veja o [guia introdutório do MoE](README-MOE.md).

## Instalação e execução

Use Python 3.10 ou mais recente. A partir da raiz do repositório, instale as dependências em um ambiente virtual. Deixe `ffmpeg` disponível no `PATH` para processar FLACs que o SoundFile não consegue ler, como a amostra PA 2019 do projeto de referência.

```powershell
python -m venv .venv
```

No Windows, rode os comandos abaixo. No Linux, use `.venv/bin/python` em lugar de `.\.venv\Scripts\python.exe`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r espectrogramas/requirements.txt
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2019-pa-real --entrada "D:/ASVspoof/2019/PA_real" --saida espectrogramas/saida
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-pa --entrada "D:/ASVspoof/2021/ASVspoof2021_PA_eval" --saida espectrogramas/saida
```

Troque os caminhos de entrada pelos diretórios já extraídos. Em `2019-pa-real`, use a raiz dos áudios da extensão PA Real. No PA 2021, use a raiz do conjunto oficial de avaliação. Se também tiver o pacote `PA.zip` do desafio de 2019, use `--base 2019-pa` e aponte para a pasta que contém `ASVspoof2019_PA_train`, `ASVspoof2019_PA_dev` e `ASVspoof2019_PA_eval`. A busca é recursiva. Também é possível passar um único FLAC em `--entrada` para testar. [PA Real 2019](https://www.asvspoof.org/index2019.html) · [PA 2021](https://zenodo.org/records/4834716)

### Configuração por máquina

Para rodar os lotes em máquinas diferentes, edite [config.txt](config.txt). Na seção `[geral]`, informe o diretório de saída, formato (`npz`, `png` ou `jpg`), resolução, número de processos, tipos e espaço mínimo livre. Na seção `[entradas]`, deixe sem `#` somente as partições que serão processadas naquela máquina. Informe o caminho absoluto até a pasta `flac` de cada uma. O exemplo vem configurado para o `dev` de 2019 no servidor capvaresca, com saída em `/home/henrique/raid/pibic-espectrogramas` no formato NPZ de 224 × 224. O caminho do eval de 2021 está comentado para ser confirmado antes de ativar.

```bash
python espectrogramas/gerar.py
```

Se preferir manter uma configuração própria para cada máquina, copie `config.txt` para outro arquivo e informe seu caminho ao executar.

```bash
python espectrogramas/gerar.py --config /caminho/config-maquina.txt
```

O treino e o desenvolvimento usam `treino_2019` e `dev_2019`. `eval_2019` permite avaliar o PA 2019 e `eval_2021` é a avaliação externa. O gerador preserva as partições mesmo quando cada máquina recebe diretamente o caminho da pasta `flac`. No formato NPZ configurado, a saída em `/home/henrique/raid/pibic-espectrogramas` fica assim:

```text
pibic-espectrogramas/
├── stft/
│   ├── 2019-pa/
│   │   ├── ASVspoof2019_PA_train/flac/PA_T_0000001.npz
│   │   ├── ASVspoof2019_PA_dev/flac/PA_D_0000001.npz
│   │   └── ASVspoof2019_PA_eval/flac/PA_E_0000001.npz
│   └── 2021-pa/
│       └── ASVspoof2021_PA_eval/flac/PA_E_1000001.npz
├── stft_alta/  (mesma estrutura)
├── multitaper/
├── lpc/
├── group_delay/
├── logmel/
├── cqt/
└── ex/
```

Cada NPZ contém uma matriz do tipo indicado na pasta. São sete arquivos por áudio quando todos os tipos estão ativados. Os exemplos PNG são gerados automaticamente em `ex/`, com as partições preservadas. Ao escolher `formato = png` ou `jpg`, a mesma estrutura recebe a extensão correspondente. Os identificadores continuam correspondendo aos protocolos originais. Para uma configuração compartilhada entre máquinas, use as mesmas opções de formato, tamanho e tipos. Os caminhos relativos em `config.txt` são resolvidos em relação à pasta do próprio arquivo de configuração. Caso existam NPZs gerados na estrutura anterior, dentro de `npz/`, execute a geração novamente para obter os arquivos individuais na nova estrutura.

O `catalogo_pa.py` também aceita o caminho direto até `flac` do PA 2021, mantendo os mesmos caminhos de saída que o gerador configurado.

### Geração integral em PNG na máquina de processamento

Para o PA 2021 completo, extraia as sete partes do arquivo oficial na mesma raiz, preservando a pasta `ASVspoof2021_PA_eval/flac`. O protocolo CM oficial contém 943.110 identificadores. Com sete mapas por áudio, o conjunto completo gera 6.601.770 imagens PNG. A resolução padrão é **224 × 224**, compatível com as dimensões de entrada usadas com frequência em redes pré-treinadas do Keras. [Keras Applications](https://keras.io/api/applications/)

Em uma amostra da base completa, a projeção para 224 × 224 foi de aproximadamente 210 GB em PNG. Recalculando a compressão de 100 áudios com um NPZ por representação e blocos de 4 KiB, a projeção para o PA 2021 foi de aproximadamente 203 GB em NPZ. Ambos os formatos geram 6.601.770 arquivos quando os sete tipos estão ativados. Na resolução nativa, a projeção anterior foi de aproximadamente 458 GB em PNG. As estimativas excluem o espaço dos FLACs e os metadados do sistema de arquivos.

```powershell
.\.venv\Scripts\python.exe espectrogramas/catalogo_pa.py --entrada "../dataset/ASVspoof2021_PA_eval" --protocolo "../dataset/protocolos-2021-pa/keys/PA/CM/trial_metadata.txt" --saida "../dataset-espectograma" --formato png
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-pa --entrada "../dataset/ASVspoof2021_PA_eval" --saida "../dataset-espectograma" --formato png --trabalhadores 6 --espaco-minimo-gb 12
```

O catálogo guarda uma coluna com o caminho de cada uma das sete representações. Ajuste os caminhos e o número de processos à máquina usada. Os exemplos de um mesmo áudio oficial na resolução padrão de 224 × 224 estão em [ex/](ex/).

| Opção | Efeito |
| --- | --- |
| `--tipos stft stft_alta` | Gera só as representações indicadas. Por padrão, gera as sete. |
| `--formato jpg` | Gera `.jpg` com qualidade 95 e sem subamostragem de cor. O padrão é `.png`, com compressão sem perdas. |
| `--formato npz` | Guarda cada mapa em um arquivo NumPy comprimido na pasta do respectivo tipo e exporta os PNGs de exemplo de um áudio em `ex/`. |
| `--tamanho 300 300` | Define uma dimensão fixa personalizada. O padrão para todos os formatos é 224 × 224. |
| `--nativo` | Conserva as dimensões originais da matriz, com largura variável conforme a duração. |
| `--limite 320 320` | No NPZ, limita largura e altura sem ampliar mapas menores. |
| `--trabalhadores 4` | Usa quatro processos. O padrão é um processo. |
| `--sobrescrever` | Refaz as imagens existentes. Use ao alterar parâmetros ou dimensões mantendo o mesmo caminho de saída. |
| `--espaco-minimo-gb 12` | Interrompe um lote quando o espaço livre cai abaixo do limite configurado. |
| `--raiz /caminho/base` | Preserva os caminhos relativos a essa raiz, mesmo ao apontar `--entrada` para uma única partição. |

Cada imagem é gravada primeiro em um arquivo temporário e movida para o destino quando a gravação termina. Ao repetir o comando, o conversor pula as imagens já presentes e completa as que faltam. Ao final, informa quantas imagens gravou, quantas já existiam e quantas falhas encontrou. O código de saída é diferente de zero se houver falhas.

Se você já gerou mapas com outro tamanho, use `--sobrescrever` para refazê-los na nova resolução. Se já gerou Log-Mel com a configuração anterior de 80 bandas, rode o comando da base com `--tipos logmel --sobrescrever`.

Nesta revisão, `stft_alta`, `multitaper` e `lpc` ocupam as vagas de `loglfb`, `fase` e `psd` na seleção. Para acrescentar os novos mapas à saída já gerada, rode o comando da base com `--tipos stft_alta multitaper lpc`.

## Nomes e protocolos

A saída segue `<saida>/<tipo>/<base>/<caminho-relativo>`. Por exemplo, `ASVspoof2019_PA_train/flac/PA_T_0000001.flac`, relativo à raiz PA 2019, vira `espectrogramas/saida/stft/2019-pa/ASVspoof2019_PA_train/flac/PA_T_0000001.png`. As demais representações usam o mesmo nome individual. A pasta `espectrogramas/saida` é ignorada pelo Git.

### Matrizes NumPy comprimidas para bases grandes

O NPZ guarda valores de 0 a 255 (`uint8`) das mesmas representações, com frequência crescente nas linhas e tempo nas colunas. Cada arquivo possui uma matriz identificada pelo tipo. Por exemplo, a STFT de `PA_E_1000001.flac` fica em `<saida>/stft/2021-pa/ASVspoof2021_PA_eval/flac/PA_E_1000001.npz`. Esse formato pode ser lido diretamente no Python para preparar as entradas do TensorFlow. [Documentação do formato NPZ](https://numpy.org/doc/stable/reference/generated/numpy.savez_compressed.html)

```powershell
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-pa --entrada "../dataset/ASVspoof2021_PA_eval" --saida "../dataset-espectograma" --formato npz --trabalhadores 6 --espaco-minimo-gb 12
```

```python
import numpy as np
from pathlib import Path

saida = Path("../dataset-espectograma")
relativo = Path("2021-pa/ASVspoof2021_PA_eval/flac/PA_E_1000001.npz")

with np.load(saida / "stft" / relativo, allow_pickle=False) as arquivo:
    stft = arquivo["stft"].astype(np.float32) / 255

with np.load(saida / "logmel" / relativo, allow_pickle=False) as arquivo:
    logmel = arquivo["logmel"].astype(np.float32) / 255
```

O limite de dimensões reduz somente os mapas que o excedem. Os arquivos NPZ contêm as matrizes quantizadas, sem a paleta de cores. Para visualização, os valores podem ser convertidos na mesma paleta `magma` usada nos PNGs. A frequência mais baixa aparece na parte inferior da imagem renderizada.

Quando `--formato npz` é utilizado, a primeira gravação processada com sucesso em cada execução também gera um PNG por representação selecionada, dentro de `<saida>/ex/<base>/<pasta-relativa>/`. Todos os exemplos correspondem ao mesmo áudio e usam as próprias matrizes do NPZ, com a paleta `magma`, sem eixos ou margens. Por exemplo, `PA_E_1000001.flac` gera `PA_E_1000001_stft.png`, entre os outros mapas. Essa exportação também funciona ao retomar uma conversão com arquivos NPZ existentes.

Com os FLACs extraídos e as chaves oficiais de 2021 disponíveis, este comando verifica se todos os identificadores do protocolo têm um áudio correspondente e gera `catalogo.csv` com os metadados originais, o caminho relativo do FLAC e uma coluna para o NPZ esperado de cada tipo.

```powershell
.\.venv\Scripts\python.exe espectrogramas/catalogo_pa.py --entrada "../dataset/ASVspoof2021_PA_eval" --protocolo "../dataset/protocolos-2021-pa/keys/PA/CM/trial_metadata.txt" --saida "../dataset-espectograma" --formato npz
```

Os protocolos oficiais continuam sendo a fonte dos rótulos, dos subconjuntos e dos identificadores. Se o protocolo traz apenas `PA_T_0000001`, monte o caminho dentro da partição oficial e acrescente `.npz`, `.png` ou `.jpg` conforme o formato utilizado. Se o carregador já monta o caminho relativo do FLAC a partir da pasta oficial, acrescente a raiz `<saida>/<tipo>/<base>` e troque a extensão com `with_suffix(".npz")` para o formato padrão do `config.txt`. Use os metadados entregues com o seu pacote, incluindo os da extensão PA Real quando você usar `2019-pa-real`. As subdivisões de avaliação do 2021 continuam definidas pelas chaves oficiais. [Base e protocolos de 2019](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45) · [Chaves e pacote de avaliação de 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

O PA 2019 do desafio usa replay simulado sob condições acústicas controladas. O PA Real 2019 é uma extensão distribuída separadamente com 2.700 áudios gravados e reproduzidos em três laboratórios. O PA 2021 também inclui replay capturado em salas reais, além de subconjuntos adicionais. Em cada base, a mesma extração vale para `bonafide` e `spoof`. Uma voz humana reproduzida e gravada novamente pode ter rótulo `spoof` em PA. [PA Real 2019](https://www.asvspoof.org/index2019.html) · [Análise oficial do ASVspoof 2021](https://arxiv.org/html/2210.02437)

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

Todos os perfis usam mono a 16 kHz. A CQT usa centros até aproximadamente 7,55 kHz e os demais mapas chegam a 8 kHz. Para os mapas de potência, o pico do mapa inteiro define 0 dB e a faixa de −80 a 0 dB ocupa 256 níveis da paleta `magma`. Essa referência conserva o contraste relativo e descarta diferenças de nível absoluto entre áudios. Na STFT de banda alta, o pico da banda inteira continua sendo a referência. O atraso de grupo usa escala assinada limitada à meia janela. O tempo corre da esquerda para a direita e as baixas frequências ficam embaixo.

O conversor usa a duração inteira do áudio, incluindo pausas e extremidades. A resolução fixa reamostra o mapa por vizinho mais próximo, o que pode descartar detalhes finos, especialmente com FFT 2048. Para preservar uma coluna por quadro e uma linha por banda ou bin de frequência, use `--nativo`. [Análise oficial da influência dos trechos sem fala](https://arxiv.org/html/2210.02437#S4.SS1)

Uma comparação entre as sete entradas requer o mesmo classificador e o mesmo protocolo de treino para cada tipo. Para medir a transferência do PA simulado para replay real, ajuste no `dev` do PA 2019 e reporte PA Real 2019 e PA 2021 separadamente. No PA 2021, use EER e min t-DCF com as chaves oficiais e indique o subconjunto avaliado. [Protocolo e métricas do PA 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

## Verificação

A geração foi verificada no Windows com `PA_T_0000001.flac` do projeto de referência e dois FLACs oficiais do PA 2021. Foram conferidos nomes, dimensões e integridade dos 21 PNGs e sete JPEGs de 300 × 300. Sinais de teste com silêncio, valor constante e tons verificaram as dimensões e a estabilidade numérica dos mapas, além do recorte em 4 kHz e dos picos do LPC. A execução com `2019-pa-real` foi verificada com o FLAC de referência. A validação com os áudios da extensão PA Real e a conversão integral das bases permanecem pendentes.
