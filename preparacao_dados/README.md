# Preparação dos dados PA

Esta etapa transforma os protocolos oficiais em tabelas que os experimentos poderão ler. Os espectrogramas já estão prontos. Agora precisamos saber a qual gravação, rótulo e ambiente cada matriz pertence.

## Como executar no servidor

Edite `preparacao_dados/config.txt` com os caminhos reais dos FLACs, protocolos CM, espectrogramas e saída. Os caminhos de 2019 seguem a organização informada do servidor capvaresca. Confirme o caminho de `trial_metadata.txt` do PA 2021 dentro de `keys/PA/CM/`. Os caminhos relativos são resolvidos a partir do arquivo de configuração.

Na raiz do repositório, com o ambiente virtual que foi usado para gerar os espectrogramas, execute:

```bash
.venv/bin/python -m preparacao_dados.gerar_catalogos
```

Para conferir apenas o treino primeiro:

```bash
.venv/bin/python -m preparacao_dados.gerar_catalogos --particoes train_2019
```

Por padrão, a saída local `preparacao_dados/saida/` fica fora do Git. Cada partição possui seu próprio CSV, resumo JSON, lista de FLACs sem registro CM e lista de falhas. A validação verifica a existência e o tamanho não nulo dos sete arquivos de cada registro, além de abrir os sete mapas de dez gravações escolhidas com semente fixa por partição. Nos NPZs, confere a chave, o tipo `uint8` e as dimensões 224 × 224. Ajuste `amostras_validacao` para conferir mais gravações. Se houver falhas, a geração daquela partição termina com erro e não publica um novo CSV. Um catálogo anterior pode continuar no disco; confira o resumo mais recente antes de usá-lo.

## Como conferir as condições de 2019 em outra máquina

Com os quatro CSVs já extraídos em `preparacao_dados/saida/`, execute na raiz do projeto:

```bash
python -m preparacao_dados.analisar_condicoes
```

O comando lê apenas os três CSVs de 2019. Cada linha de `saida/condicoes_2019.csv` resume uma condição em uma partição. As colunas `AA` a `CC` detalham os ataques e somam o total de `spoof` da linha. Confira também os IDs e locutores em comum impressos no terminal. Essa comparação detecta coincidências de identificadores, mas não testa se duas gravações têm conteúdo acústico idêntico.

## Por que usar os protocolos?

O protocolo CM (countermeasure) informa quais gravações entram na detecção de ataques e seus rótulos. O nome do FLAC identifica a gravação. `bonafide` significa fala genuína e recebe classe `0`; `spoof` significa ataque e recebe classe `1`. A voz reproduzida em um alto-falante pode originalmente pertencer a uma pessoa real, porém o replay é um ataque.

Em 2019, existem arquivos nas partições dev e eval além das contagens CM publicadas no desafio. A tabela usa as linhas CM com rótulo explícito e relata separadamente todos os FLACs sem correspondência. Não atribuímos classes aos arquivos extras. Um ID presente no protocolo sem FLAC ou espectrograma correspondente é uma falha.

| Arquivo | Uso |
| --- | --- |
| `train_2019.csv` | Treino dos modelos e especialistas. |
| `dev_2019.csv` | Validação e escolha de hiperparâmetros. |
| `eval_2019.csv` | Avaliação interna. |
| `eval_2021.csv` | Avaliação externa, após fixar os modelos e o protocolo experimental. |

## O que significa cada informação

| Colunas | Significado |
| --- | --- |
| `base`, `particao`, `id`, `locutor` | Identidade da edição, partição, gravação e locutor. |
| `rotulo`, `classe` | Rótulo oficial e classe numérica. |
| `condicao_acustica`, `tamanho_sala`, `reverberacao`, `distancia_fonte_asv` | Em 2019, o código de três letras representa a combinação de categorias acústicas: tamanho de sala, reverberação e distância entre locutor e microfone ASV. |
| `ataque`, `distancia_atacante_locutor`, `qualidade_replay` | Código de replay 2019 e suas duas categorias quando fornecidas. |
| `sala_asv`, `microfone_asv`, `sala_atacante`, `microfone_atacante`, `dispositivo_replay` | Metadados originais do PA 2021 sobre o sistema ASV e o ambiente de ataque. |
| `recorte`, `subconjunto` | Metadados PA 2021 (`trim`/`notrim` e `eval`/`progress`/`hidden`). |
| `flac` | Caminho relativo à entrada FLAC da respectiva partição configurada. |
| `stft`, `stft_alta`, `multitaper`, `lpc`, `group_delay`, `logmel`, `cqt` | Caminhos relativos à raiz dos espectrogramas. |

Colunas sem informação no protocolo ficam vazias. Os códigos de 2019 são condições simuladas; por exemplo, `abc` identifica uma combinação de categorias e pode agrupar diferentes salas físicas. O PA 2021 possui seus próprios identificadores de salas. A tabela preserva os dois sistemas de metadados e não atribui uma dificuldade inventada. Para definir especialistas e salas inéditas, vamos usar esses códigos e documentar os critérios antes do treino.

Em 2021, o pacote de avaliação distingue os subconjuntos `eval`, `progress` e `hidden`, inclusive os recortes de silêncio. O CSV preserva todos os registros; para o experimento usaremos o subconjunto oficial definido previamente. [Protocolo PA 2019](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf) · [Metadados PA 2021](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/README.md)

## Teste de carregamento no TensorFlow

Depois de conferir o catálogo de treino, instale o TensorFlow no ambiente adequado da máquina de treino.

```bash
.venv/bin/python -m pip install -r preparacao_dados/requirements-tensorflow.txt
.venv/bin/python -m preparacao_dados.carregamento --particao train_2019 --tipo stft --lote 8
```

O teste lê um lote usando `tf.data.Dataset`. Cada NPZ contém uma matriz de 224 × 224. Nós invertemos o eixo de frequências para corresponder à orientação da imagem de exemplo e replicamos o canal em três canais, chegando a `(8, 224, 224, 3)` para um lote completo. O valor continua no intervalo 0–255 em `float32`; o pré-processamento específico da arquitetura será aplicado no modelo. Para treino, a ordem dos registros é embaralhada com semente configurável. Para validação e teste, a ordem do CSV é preservada.

O carregamento ocorre conforme os lotes são consumidos, evitando carregar todas as representações em RAM. Este teste ainda não treina um classificador. Na próxima etapa, a ResNet50 receberá o STFT e poderá aprender a distinguir as duas classes. A mesma interface permitirá comparar os demais espectrogramas.
