# 05 · Dos pacotes ao primeiro lote de treino

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

O conversor já gerou os mapas e o gerador de catálogos conferiu os caminhos no servidor de origem. Depois de transferir os pacotes, confira os [55.800 arquivos da primeira rodada](10-treino-p1.md#3-conferir-a-transferência-e-testar-com-64-áudios-reais) antes do primeiro treino completo na GPU.

## O que precisa acompanhar o experimento

| Objetivo | Arquivos que você precisa |
| --- | --- |
| Repetir a análise acústica | Os três CSVs de 2019. O [analisador](../preparacao_dados/analisar_condicoes.py) lê os metadados. |
| Testar o primeiro lote | `train_2019.csv` e os NPZs STFT correspondentes. |
| Treinar e validar o primeiro modelo | CSVs e STFT de treino e desenvolvimento de 2019, com os filtros de condição escolhidos. |
| Comparar os sete mapas | Os respectivos tipos, sempre com os mesmos IDs. |
| Testar forma de onda e Log-Mel | Além do CSV e dos NPZs de Log-Mel, será preciso disponibilizar os FLACs originais. |

### O que levar para a comparação híbrida

O pacote `catalogos.tar.gz` guarda caminhos para os originais. Os pacotes dos sete mapas guardam matrizes. Para a proposta de [forma de onda e Log-Mel com autoatenção](06-modelos-e-metricas.md#representação-híbrida), vamos precisar também dos **FLACs originais** ou de um volume que permita às duas máquinas lerem esses arquivos. Comece com treino e desenvolvimento de 2019. A base de 2021 seguirá reservada. Podemos seguir com a referência STFT antes de movimentar os áudios.

**Exemplo de pareamento para implementação futura.** Para `PA_T_0000001`, escolha a linha desse ID em `train_2019.csv`. Resolva `flac` a partir da pasta indicada pela chave `flac` da seção `[train_2019]` e `logmel` a partir da raiz `espectrogramas`. Confira se ambos os nomes têm o mesmo ID. O [carregador atual](../preparacao_dados/carregamento.py) lê um mapa por vez. Para ler os dois ramos, ainda vamos implementar os passos abaixo.

1. Decodificar o FLAC e padronizar o sinal em mono a 16 kHz. Se escolher o intervalo de 0,5 s até 2,5 s de uma gravação suficientemente longa, as amostras correspondentes serão `onda[8000:40000]`. O fim é exclusivo.
2. Aplicar qualquer aumento comum **uma única vez** ao trecho escolhido. Decidir se o treino usará a duração integral ou um recorte. Na validação e no teste a regra deve ser determinística.
3. Para recortes, calcular o Log-Mel diretamente desse trecho com parâmetros fixados. O mapa atual de 224 colunas representa o arquivo inteiro normalizado pelo pico da gravação. Um recorte arbitrário dessas colunas não garante as mesmas bordas e referência de potência do trecho decodificado.
4. Entregar o par `(onda, logmel)` com um único rótulo e guardar o ID. Ao combinar durações variáveis, marcar as posições preenchidas artificialmente para que não recebam atenção. No teste de alinhamento, conferir se um evento da onda aparece na mesma região de tempo no mapa antes da fusão.

Se uma variante utilizar Log-Mel recalculado a partir de trechos, o controle H2 também precisa usar exatamente esse Log-Mel. Assim evitamos confundir o efeito da representação híbrida com uma mudança na geração da entrada.

### Transferir e verificar no Linux

Os pacotes de transferência foram organizados por tipo. A pasta de origem usada foi `~/raid/pibic-espectrogramas/transferencia/`. Na máquina de destino, os comandos abaixo supõem que os pacotes já foram copiados para uma pasta nova `transferencia/` na raiz do projeto. Confira a disponibilidade de espaço e de inodes (entradas disponíveis para arquivos) antes de extrair milhões de matrizes.

```bash
df -h .
df -i .
tar -tzf transferencia/catalogos.tar.gz
tar -tzf transferencia/stft.tar.gz | head -n 6
```

Se trouxe todos os pacotes, valide-os com `(cd transferencia && sha256sum -c SHA256SUMS)`. Se trouxe só os catálogos e a STFT, use o trecho abaixo. Confira se aparecem **dois** resultados `OK` antes da extração.

```bash
(cd transferencia && grep -E '  (catalogos|stft)\.tar\.gz$' SHA256SUMS | sha256sum -c -)
tar -xkzf transferencia/catalogos.tar.gz
tar -xkzf transferencia/stft.tar.gz
```

A opção `-k` evita substituir arquivos existentes. Use uma pasta de destino nova ou confira eventuais conflitos. Os arquivos terminados em `.part` são incompletos. Os CSVs devem aparecer em `preparacao_dados/saida/`, e a STFT em `pibic-espectrogramas/stft/`. Se já tem os CSVs locais, basta apontar para eles e extrair o tipo desejado.

### Ajustar os caminhos sem editar os CSVs

Copie [gpu.exemplo.txt](../experimentos/p1_treino_2019/config.exemplo.txt) para `preparacao_dados/saida/gpu.txt`. Esse arquivo ficará na pasta ignorada pelo Git. Ajuste a seção inicial e confira a [cota de memória da placa](10-treino-p1.md#como-compartilhar-a-placa) na seção `[gpu]`.

```ini
[geral]
espectrogramas = /caminho/absoluto/pibic-espectrogramas
saida = .
formato = npz
tamanho = 224 224
```

Aqui `saida = .` aponta para a pasta do próprio `gpu.txt`, onde estão os CSVs. A raiz dos mapas deve ser a pasta que contém `stft/`. Se você apontar diretamente para `stft/`, o leitor vai procurar `stft/stft/...`.

## Inspecionar um NPZ antes de instalar o TensorFlow

Salve o trecho como um script local de teste ou execute-o em um interpretador Python aberto na raiz do projeto. Ele identifica a gravação pela linha do treino, encontra o arquivo e imprime o tipo e os limites reais da matriz.

```python
import csv
from pathlib import Path
import numpy as np

raiz = Path("pibic-espectrogramas")  # ajuste se os NPZs estiverem em outro disco
with Path("preparacao_dados/saida/train_2019.csv").open(encoding="utf-8", newline="") as f:
    registro = next(csv.DictReader(f))

tipo = "stft"
with np.load(raiz / registro[tipo], allow_pickle=False) as arquivo:
    matriz = arquivo[tipo]
    print(registro["id"], registro["rotulo"], matriz.shape, matriz.dtype)
    print(matriz.min(), matriz.max())
    assert matriz.shape == (224, 224) and matriz.dtype == np.uint8
```

Para o catálogo atual, o primeiro ID é `PA_T_0000001`, com rótulo `bonafide`. O lote embaralhado pode começar com outro ID.

### O que já foi testado localmente

Com o FLAC de exemplo `PA_E_1000001`, o conversor gravou uma STFT e um Log-Mel de teste sem falhas. Abrimos os dois com `ler_matriz` e conferimos a forma `(224, 224, 3)`. Isso exercita a leitura NumPy e a preparação dos canais. A execução com dados reais no serra2 já completou a primeira rodada dos sete mapas. Os [resultados do piloto](11-resultados-piloto.md) registram as métricas.

## Teste de carregamento no TensorFlow

Crie o ambiente com `python -m venv .venv` se necessário. Instale as dependências no Python dessa máquina. Para a configuração personalizada, troque o segundo comando pelo da seção seguinte.

```bash
.venv/bin/python -m pip install -r preparacao_dados/requirements-tensorflow.txt
.venv/bin/python -m preparacao_dados.carregamento --particao train_2019 --tipo stft --lote 8
```

O teste lê um lote usando `tf.data.Dataset`. Cada NPZ contém uma matriz de 224 × 224. Nós invertemos o eixo de frequências para corresponder à orientação da imagem de exemplo e replicamos o canal em três canais, chegando a `(8, 224, 224, 3)` para um lote completo. O valor continua no intervalo 0–255 em `float32`; o pré-processamento específico da arquitetura será aplicado no modelo. Para treino, a ordem dos registros é embaralhada com semente configurável. Para validação e teste, a ordem do CSV é preservada.

O carregamento ocorre conforme os lotes são consumidos. O comando acima termina no primeiro lote. Para treinar o classificador, siga o [guia da P1 com STFT e ResNet50](10-treino-p1.md).

## Executar o teste com uma cópia de configuração

Os comandos acima usam o arquivo padrão do repositório. Se criou o `gpu.txt` do exemplo, instale as dependências da mesma maneira e execute o teste com o caminho explícito:

```bash
.venv/bin/python -m preparacao_dados.carregamento --config preparacao_dados/saida/gpu.txt --particao train_2019 --tipo stft --lote 8
```

No Windows, use `.venv\Scripts\python.exe` no lugar de `.venv/bin/python`. Para testar a leitura basta uma instalação compatível de TensorFlow em CPU. Na máquina de treino, verifique também quais dispositivos o próprio ambiente enxerga:

```bash
.venv/bin/python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

Um resultado `[]` significa que aquele processo não detectou GPUs. O sucesso de `nvidia-smi` em outra máquina ou em outro contêiner não garante essa detecção. [Instalação oficial do TensorFlow](https://www.tensorflow.org/install/pip)

### Como explicar as dimensões

| Passo em [carregamento.py](../preparacao_dados/carregamento.py) | Forma | O que aconteceu |
| --- | --- | --- |
| CSV | Uma linha | Escolhemos o caminho pela coluna `stft` e o alvo por `classe`. |
| `ler_matriz` | `(224, 224)` | Abrimos a chave homônima com `allow_pickle=False`, conferimos tipo e dimensões. |
| Inversão e cópia | `(224, 224, 3)` | Invertemos as linhas e repetimos o mesmo valor nos três canais. Uma imagem em tons de cinza passa a caber na interface da rede. |
| `criar_dataset` | `(8, 224, 224, 3)` | O lote reúne oito imagens. As classes formam um vetor `(8,)` de inteiros. O último lote pode ser menor. |

O primeiro eixo é o número de gravações. Os dois seguintes são altura e largura. O último é o número de canais. Três cópias do mesmo pixel continuam trazendo uma única medida acústica. Oito imagens nesse formato ocupam cerca de 4,6 MiB em `float32`, antes dos buffers do carregador e dos cálculos da rede.

### Por que o programa lê em lotes?

O carregador avulso percorre o CSV e embaralha até 4.096 caminhos por vez no treino. O treinador da P1 já tem os registros validados em memória e embaralha a lista completa a cada época antes de abrir os arquivos. `map` chama o leitor NumPy em paralelo, `batch` agrupa as imagens e `prefetch` prepara dados enquanto a rede processa o lote anterior. No desenvolvimento, a ordem fica fixa para associar cada escore ao ID correto. [Guia de entrada com tf.data](https://www.tensorflow.org/guide/data)

### Como decidir se o teste passou

- Confira um lote com formato `(8, 224, 224, 3)`, tipo `float32` e oito classes em `{0, 1}`. Um lote pode conter só ataques devido ao desbalanceamento.
- Se aparecer `FileNotFoundError`, junte a raiz à coluna da linha e confira se o arquivo foi extraído naquele caminho.
- Se aparecer `KeyError`, compare o cabeçalho do CSV e `arquivo.files` com o tipo solicitado.
- Se aparecer `NPZ incompatível`, confira o tamanho e o tipo do dado. A resolução nativa geralmente exige outra estratégia para formar os lotes.

### Testar a primeira rodada da P1

Após [gerar os CSVs filtrados](04-catalogos.md#p1-separar-as-condições-de-treino-e-teste), faça uma cópia de `gpu.txt` chamada `preparacao_dados/saida/gpu-grupo-0.txt`. Nessa cópia, mantenha a raiz dos espectrogramas e coloque `saida = p1/grupo_0`. Assim, o carregador lê as listas da rodada sem duplicar os mapas.

```bash
.venv/bin/python -m preparacao_dados.carregamento --config preparacao_dados/saida/gpu-grupo-0.txt --particao train_2019 --tipo stft --lote 8
.venv/bin/python -m preparacao_dados.carregamento --config preparacao_dados/saida/gpu-grupo-0.txt --particao dev_2019 --tipo stft --lote 8
```

O ajuste em `gpu-grupo-0.txt` vale para o carregador avulso. **Para treinar, use o `gpu.txt` original com `saida = .`**. O [programa de treino](10-treino-p1.md) acrescenta sozinho a pasta da rodada indicada por `--grupo`.

[Voltar ao índice](README.md) · [Próximo capítulo: modelos e métricas](06-modelos-e-metricas.md)
