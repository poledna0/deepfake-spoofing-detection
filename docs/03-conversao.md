# 03 · Gerar e conferir os espectrogramas

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

O conversor lê FLACs e gera sete representações tempo-frequência para o ASVspoof 2019 PA Real e o ASVspoof 2021 PA. Também aceita o PA simulado de 2019, usado no desafio original. A estrutura segue o projeto de referência, com uma pasta por representação, caminho relativo preservado e imagens sem eixos nem bordas. [Gerador em lote do projeto de referência](https://github.com/poledna0/ASVspoof-Spectrogram/blob/main/espectograma/main.py)

Para começar pelos conceitos de replay, espectrograma, CMR e mistura de especialistas, veja o [guia de fundamentos](01-fundamentos.md), o [exemplo de MoE](06-modelos-e-metricas.md) e a [revisão de CMR](08-literatura.md).

**Se você já recebeu os NPZs**, avance para [catálogos](04-catalogos.md) ou [transferência](05-tensorflow.md). Os comandos deste capítulo servem para reproduzir ou ampliar a geração. Trabalhe em uma saída separada se quiser experimentar novos parâmetros.

| Programa | Quando usar |
| --- | --- |
| [main.py](../espectrogramas/main.py) | Um único arquivo ou uma raiz. Permite inspecionar uma representação antes de iniciar milhões de gravações. |
| [gerar.py](../espectrogramas/gerar.py) | Várias partições configuradas. Valida as entradas e inicia uma chamada do conversor por vez. |
| [caminhos.py](../espectrogramas/caminhos.py) | Módulo compartilhado que monta os caminhos relativos. |
| [representacoes.py](../espectrogramas/representacoes.py) | Onde estão os parâmetros e os cálculos explicados no [capítulo 02](02-espectrogramas.md). |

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

## Primeiro teste com um FLAC

Substitua o caminho pelo de um FLAC existente. O comando é igual nos dois sistemas com o ambiente virtual ativado.

```bash
python espectrogramas/main.py --base 2019-pa --entrada "/dados/ASVspoof2019_PA_train/flac/PA_T_0000001.flac" --saida espectrogramas/saida/teste --formato npz --tipos stft logmel
```

Espere dois NPZs e uma prévia PNG por tipo. Abra a STFT com o [exemplo em Python](05-tensorflow.md). Se o log acusar `flac decoder lost sync`, confira `ffmpeg -version` no mesmo ambiente. O código tenta SoundFile, mistura os canais pela média e reamostra quando necessário. Se a biblioteca falhar na leitura, tenta FFmpeg com um canal e 16 kHz. Se ambos falharem, confira o arquivo original e registre o erro antes de repetir o lote.

## Configuração por máquina

**Dois nomes para o mesmo treino:** `treino_2019` identifica a entrada no conversor. A preparação usa `train_2019` para nomear o CSV e selecionar a partição no carregador. Os dois apontam para `ASVspoof2019_PA_train/flac`.

Para rodar os lotes em máquinas diferentes, edite [config.txt](../espectrogramas/config.txt). Na seção `[geral]`, informe o diretório de saída, formato (`npz`, `png` ou `jpg`), resolução, número de processos, tipos e espaço mínimo livre. Na seção `[entradas]`, deixe sem `#` somente as partições que serão processadas naquela máquina. Informe o caminho absoluto até a pasta `flac` de cada uma. A configuração versionada ativa treino, desenvolvimento e avaliação de 2019 e avaliação de 2021. A saída é NPZ de 224 × 224. Ao testar em outra máquina, comente todas as entradas indisponíveis antes de rodar.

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

## Alternativa em PNG e estimativas de armazenamento

Para o PA 2021 completo, extraia as sete partes do arquivo oficial na mesma raiz, preservando a pasta `ASVspoof2021_PA_eval/flac`. O protocolo CM oficial contém 943.110 identificadores. Com sete mapas por áudio, o conjunto completo gera 6.601.770 imagens PNG. A resolução padrão é **224 × 224**, compatível com as dimensões de entrada usadas com frequência em redes pré-treinadas do Keras. [Keras Applications](https://keras.io/api/applications/)

Em uma amostra da base completa, a projeção para 224 × 224 foi de aproximadamente 210 GB em PNG. Recalculando a compressão de 100 áudios com um NPZ por representação e blocos de 4 KiB, a projeção para o PA 2021 foi de aproximadamente 203 GB em NPZ. Ambos os formatos geram 6.601.770 arquivos quando os sete tipos estão ativados. Na resolução nativa, a projeção anterior foi de aproximadamente 458 GB em PNG. As estimativas excluem o espaço dos FLACs e os metadados do sistema de arquivos.

```powershell
.\.venv\Scripts\python.exe espectrogramas/catalogo_pa.py --entrada "../dataset/ASVspoof2021_PA_eval" --protocolo "../dataset/protocolos-2021-pa/keys/PA/CM/trial_metadata.txt" --saida "../dataset-espectograma" --formato png
.\.venv\Scripts\python.exe espectrogramas/main.py --base 2021-pa --entrada "../dataset/ASVspoof2021_PA_eval" --saida "../dataset-espectograma" --formato png --trabalhadores 6 --espaco-minimo-gb 12
```

O catálogo auxiliar guarda uma coluna com o caminho de cada uma das sete representações. Ajuste os caminhos e o número de processos à máquina usada. Os exemplos de um mesmo áudio oficial na resolução padrão de 224 × 224 estão em [galeria do projeto](02-espectrogramas.md).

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

Antes da quantização, o conversor confere se todos os valores são finitos. Se encontrar NaN ou infinito, registra a falha com o caminho do áudio. Cada mapa é gravado primeiro em um arquivo temporário e movido para o destino quando a gravação termina. Ao repetir o comando, o conversor pula os arquivos já presentes e completa os que faltam. Ao final, informa quantos gravou, quantos já existiam e quantas falhas encontrou. O código de saída é diferente de zero se houver falhas.

**Se os pacotes já estão prontos**, confira a transferência e use a [varredura da P1](10-treino-p1.md#3-conferir-a-transferência-e-testar-com-32-arquivos-reais) para localizar problemas. A retomada do conversor verifica a presença dos arquivos. Um NPZ truncado ainda pode estar presente. Para recuperar um caso isolado de 2019, use o caminho original do FLAC, a mesma raiz de saída e somente o tipo afetado. Exemplo para um único ID de treino, após confirmar a falha e guardar uma cópia do arquivo suspeito.

```bash
python espectrogramas/main.py --base 2019-pa --entrada "$PA2019/ASVspoof2019_PA_train/flac/PA_T_0000201.flac" --saida "$MAPAS" --formato npz --tipos stft --tamanho 224 224 --sobrescrever
```

Defina `PA2019` como a pasta que contém `ASVspoof2019_PA_train` e `MAPAS` como a pasta que contém `stft`. Troque o ID, a partição e o tipo pelos valores da linha afetada e confira o resultado antes de transferi-lo.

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

## Verificação

Nos primeiros testes, a geração foi verificada no Windows com `PA_T_0000001.flac` do projeto de referência e dois FLACs oficiais do PA 2021. Foram conferidos nomes, dimensões e integridade dos 21 PNGs e sete JPEGs de 300 × 300. Sinais de teste com silêncio, valor constante e tons verificaram as dimensões e a estabilidade numérica dos mapas, além do recorte em 4 kHz e dos picos do LPC. A execução com `2019-pa-real` foi verificada com o FLAC de referência. As quatro partições configuradas já foram convertidas no servidor. A validação da extensão PA Real continua pendente. Consulte os [totais registrados](07-plano-experimental.md).

O exemplo NumPy divide por 255 para inspecionar os valores entre 0 e 1. O [carregador de treino](05-tensorflow.md) conserva a escala de 0 a 255 até a etapa de pré-processamento da arquitetura.

## Como trabalhar em mais de uma máquina

1. Faça uma cópia local da configuração e ative só as entradas daquela máquina. O script confere todas elas antes de começar. Em 2019, o nome da pasta acima de `flac` identifica a partição.
2. Selecione conjuntos de entrada separados. Os processos configurados em `trabalhadores` dividem os áudios de uma tarefa. O lançador passa à próxima partição quando a anterior termina com sucesso.
3. Compare formato, tamanho e tipos em cada máquina. Se mudar o cálculo, prefira uma nova pasta de saída. O conversor decide o que pular pela existência do destino, sem ler a configuração que gerou cada matriz.
4. Verifique o resumo de cada partição. Some `gravadas + puladas` e compare com o número de FLACs multiplicado pelos tipos solicitados. Se houve erro, investigue os IDs antes de gerar o catálogo.

**Como uma retomada funcionou no treino.** O log registrou 375.054 arquivos novos e 2.946 existentes. A soma dá 378.000, ou 54.000 gravações × 7 tipos. Um contador de arquivos existentes inclui mapas de execuções anteriores. Os registros publicados no CSV passam pela [conferência de integridade](04-catalogos.md).

| Sintoma | Primeira verificação |
| --- | --- |
| O lote parou por pouco espaço | Confira a partição de saída. O programa compara GB decimais antes de começar e a cada 256 resultados. |
| O NPZ existe mas o leitor acusa uma chave ausente | Compare a chave com o tipo da pasta. Arquivos antigos podem ter sido gravados no formato agrupado. |
| Só aparecem exemplos em `ex/` | Abra a pasta do tipo, por exemplo `stft/`, para encontrar os NPZs por gravação. |
| O log diz que tudo foi pulado | Veja se os caminhos já existem. O conversor também tenta exportar a prévia na retomada. |

[Voltar ao índice](README.md) · [Próximo capítulo: protocolos e catálogos](04-catalogos.md)
