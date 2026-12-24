# 04 · Dos protocolos aos catálogos de treino

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

## Siga uma linha real do treino

O protocolo de 2019 identifica uma tentativa por locutor, ID de gravação, condição, ataque e rótulo. Veja os campos do primeiro registro do nosso `train_2019.csv`, na ordem do protocolo:

```text
PA_0079 PA_T_0000001 aaa - bonafide
```

1. `PA_0079` é quem fala. Esse locutor pode aparecer em várias linhas.
2. `PA_T_0000001` é a gravação. O catálogo usa esse identificador para localizar os sete mapas do mesmo exemplo.
3. `aaa` identifica uma combinação de categorias acústicas de 2019.
4. `-` indica que a tentativa genuína não tem dispositivo de ataque associado.
5. `bonafide` é a resposta esperada. O projeto a codifica como `classe = 0`.

O [gerador](../preparacao_dados/gerar_catalogos.py) lê os protocolos com `ler_protocolo`, indexa os áudios com `indexar_flacs` e cruza os IDs em `gerar_particao`. O exemplo acima recebe `flac = PA_T_0000001.flac` e `stft = stft/2019-pa/ASVspoof2019_PA_train/flac/PA_T_0000001.npz`. Para consultar outra representação, escolha a coluna correspondente da mesma linha.

**Uma gravação conta uma vez.** Se cada mapa virasse um exemplo independente e fizéssemos uma divisão aleatória por imagem, a STFT de uma gravação poderia ir para o treino e o Log-Mel dela para o teste. O CSV mantém os sete caminhos juntos. O código de seleção ainda precisa respeitar as partições e condições definidas no plano.

## Qual programa usar?

| | [catalogo_pa.py](../espectrogramas/catalogo_pa.py) | [gerar_catalogos.py](../preparacao_dados/gerar_catalogos.py) |
| --- | --- | --- |
| Finalidade | Inventário auxiliar do PA 2021. | Catálogos dos experimentos de 2019 e 2021. |
| Conferência | IDs do protocolo contra FLACs. Monta os caminhos previstos dos mapas. | Compara IDs, verifica arquivos de cada tipo e abre uma amostra. |
| Saída | `catalogo.csv` com colunas próprias, sem a classe numérica usada pelo carregador. | Um CSV por partição, com classe, caminhos e relatórios. |

Se os CSVs já foram gerados, vá direto para a [análise das condições](#como-conferir-as-condições-de-2019-em-outra-máquina). Só a geração dos catálogos exige ler as pastas de FLAC e conferir os espectrogramas.

O mesmo conjunto de CSVs pode ser reutilizado para arquiteturas diferentes. O catálogo permanece ligado ao protocolo que lhe deu origem. Guarde a versão desse protocolo junto ao registro de cada execução.

## Como executar no servidor

Os comandos abaixo usam Linux. Se você ainda não criou o ambiente virtual, siga a [instalação do conversor](03-conversao.md#instalação-e-execução). No Windows, substitua `.venv/bin/python` por `.venv\Scripts\python.exe`.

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

Com os três CSVs de 2019 já extraídos em `preparacao_dados/saida/`, execute na raiz do projeto:

```bash
python -m preparacao_dados.analisar_condicoes
```

O comando lê apenas os três CSVs de 2019. Se os arquivos estiverem em outra pasta, passe `--config` apontando para uma configuração em que `[geral]` indique a pasta correta no campo `saida`. Cada linha de `saida/condicoes_2019.csv` resume uma condição em uma partição. As colunas `AA` a `CC` detalham os ataques e somam o total de `spoof` da linha. Confira também os IDs e locutores em comum impressos no terminal. Essa comparação detecta coincidências de identificadores, mas não testa se duas gravações têm conteúdo acústico idêntico.

### Como ler o resultado do analisador

Com o conjunto usado no projeto, o terminal mostra 54.000, 29.700 e 134.730 gravações nas partições de 2019. Abra `preparacao_dados/saida/condicoes_2019.csv` e confira se as duas colunas de classe têm contagens positivas em cada linha. Se uma classe estiver ausente, não será possível calcular um EER isolado para aquele grupo. Nesta análise, todas as 81 linhas contêm gravações das duas classes.

## Quem fala, em que ambiente e o que ficou de fora?

Para testar a especialização por ambiente, precisamos separar **quem fala** de **onde e como o áudio foi captado**. Imagine um locutor dizendo a mesma frase em duas situações. Podemos mudar a posição do microfone dentro da mesma sala. A combinação acústica muda, mesmo que a sala continue a mesma. Duas salas também podem ter tamanho e reverberação na mesma faixa. Por isso precisamos dizer qual fator foi reservado.

| Pergunta | PA 2019 simulado | PA 2021, subconjunto `eval` |
| --- | --- | --- |
| Quem fala? | `locutor`. Há 20 IDs no treino, 20 na validação e 67 no teste. | `locutor`. Há 67 IDs. |
| Onde ocorre a verificação? | `condicao_acustica` combina tamanho da sala, reverberação e distância até o microfone. | `sala_asv` identifica a sala de verificação, de `R1` a `R9`. |
| Onde se capturou o áudio para o ataque? | O código de ataque indica uma categoria de distância e a qualidade de reprodução. O protocolo CM usado aqui não fornece um ID individual da sala. | `sala_atacante` identifica a sala de captura, de `r1` a `r9`, quando aplicável. |

**O que o piloto controla.** O locutor de treino `PA_0079` aparece nas 27 condições. Se apenas separássemos os locutores, cada rede ainda poderia treinar com as 27 combinações. O [gerador de rodadas](../preparacao_dados/dividir_condicoes.py) mantém a divisão de pessoas das partições oficiais e retira combinações inteiras do treino e da validação. O modelo recebe o áudio representado pela STFT. Os códigos e os IDs servem para montar as listas e conferir os erros.

**O que significa uma condição vista.** O plano oficial de 2019 explica que a avaliação usa outras simulações dentro das mesmas categorias. Assim, um código já visto pode corresponder a uma resposta acústica específica nova. Reservar o código completo torna inédita também a combinação das três categorias. Para investigar um fator específico, podemos reservar todos os códigos de uma faixa de reverberação. [Protocolo de 2019, seção 4.2](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=7)

**Conferência entre edições.** Nos CSVs locais, os 67 IDs de locutor de `eval_2019` coincidem com os 67 IDs do subconjunto `eval` de 2021. Nenhum deles aparece no treino ou desenvolvimento de 2019. A transferência mede a mudança de base com locutores novos em relação ao treino. Não podemos tratar os dois testes como populações independentes de locutores. A coincidência dos IDs, sozinha, também não prova que duas gravações usam o mesmo trecho de fala.

Para reproduzir essa conferência na raiz do projeto, rode este trecho em Python. Ele lê apenas IDs, sem consultar os rótulos de teste nem gerar predições:

```python
import csv
from pathlib import Path

def locutores(nome):
    with Path(f"preparacao_dados/saida/{nome}.csv").open(encoding="utf-8-sig", newline="") as f:
        return {r["locutor"] for r in csv.DictReader(f)
                if nome != "eval_2021" or r["subconjunto"] == "eval"}

externos = locutores("eval_2021")
for nome in ("train_2019", "dev_2019", "eval_2019"):
    print(nome, len(locutores(nome) & externos), "IDs em comum com 2021 eval")
```

Para a avaliação externa, vamos apresentar os resultados por sala de verificação com os modelos já congelados. Os IDs de sala e locutor do teste não entram como pistas de decisão. [Chaves e fatores de 2021](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/README.md)

## P1: separar as condições de treino e teste

O primeiro piloto do orientador compara o mesmo classificador em duas situações: uma combinação acústica presente no treino e outra reservada. Usamos a [divisão por grupos do plano](07-plano-experimental.md#como-separar-condições-antes-do-treino). Esta é uma proposta de divisão do projeto dentro das partições de 2019. Os CSVs oficiais de entrada ficam intactos.

Com os três CSVs de 2019 em `preparacao_dados/saida/`, rode na raiz do projeto:

```bash
python -m preparacao_dados.dividir_condicoes --grupo 0
```

O [script](../preparacao_dados/dividir_condicoes.py) confere os IDs, os locutores, as duas classes e os 27 códigos em cada partição. Ele interrompe a geração em caso de sobreposição de IDs ou locutores entre partições. Depois, exclui o grupo reservado do treino e da validação e divide o teste oficial em dois CSVs. Os caminhos dos NPZs são preservados.

| Arquivo em `preparacao_dados/saida/p1/grupo_0/` | Genuínos | Replays | Uso |
| --- | ---: | ---: | --- |
| `train_2019.csv` | 3.600 | 32.400 | Ajustar pesos nas 18 combinações permitidas. |
| `dev_2019.csv` | 3.600 | 16.200 | Selecionar configurações nas mesmas 18 combinações. |
| `eval_2019_vistas.csv` | 12.060 | 77.760 | Medir EER nas combinações conhecidas depois de fixar o modelo. |
| `eval_2019_ineditas.csv` | 6.030 | 38.880 | Medir EER nas nove combinações reservadas com os mesmos pesos. |

**Exemplo com `aaa`.** Na rodada 0, o modelo não recebe as linhas `aaa` de treino nem de desenvolvimento. As 4.990 tentativas `aaa` da avaliação ficam no arquivo de inéditas. Já `aab` aparece no treino e no desenvolvimento. As suas 4.990 tentativas de avaliação vão para o arquivo de vistas.

Repita com `--grupo 1` e `--grupo 2` para gerar as outras rodadas. Use `--config` se os CSVs originais estiverem em outra pasta. Em cada rodada, comece o treino a partir da mesma inicialização de referência, sem reaproveitar pesos aprendidos em outra rodada. Juntar os CSVs de treino das três rodadas reintroduziria as condições reservadas.

O PA 2021 fica fora deste comando. Cada grupo testa **combinações de categorias**. A [reserva de um nível inteiro de dificuldade](07-plano-experimental.md) será outra experiência.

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

## Como interpretar os protocolos de cada edição

### PA 2019 · duas sequências de letras

O código acústico usa letras **minúsculas**. Em `abc`, a primeira letra identifica a categoria de tamanho da sala, a segunda a categoria de reverberação e a terceira a categoria de distância entre a fonte e o microfone de verificação. Há três opções para cada posição: `3 × 3 × 3 = 27`. Mudar de `aaa` para `aab` altera só a categoria de distância. Diferentes simulações podem compartilhar o mesmo código.

O ataque usa **maiúsculas**. Em `AB`, a primeira letra indica uma faixa de distância entre o atacante e o locutor na captura. A segunda identifica uma categoria de qualidade do equipamento de reprodução. Há `3 × 3 = 9` combinações. Veja o [cenário oficial e o diagrama de reprodução](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=6).

**Exemplo que você pode conferir no relatório.** Em `train`, a linha `aaa` soma 404 gravações de cada um dos ataques AA, AB e AC, 80 de cada um de BA, BB e BC e 116 de cada um de CA, CB e CC. Temos `3 × (404 + 80 + 116) = 1.800` ataques. Somando 200 genuínos, chegamos a 2.000 registros nessa condição. Duas condições podem ter o mesmo total de replays e distribuições de ataque diferentes.

### PA 2021 · a coluna que evita misturar avaliações

A coluna `particao` vale `eval` para o pacote inteiro de 2021. Dentro dele, a coluna **`subconjunto`** distingue as linhas do protocolo. A soma de todos os registros de 2021 aparece nos catálogos para conferência de integridade. A avaliação externa principal proposta usa apenas `subconjunto == "eval"`. Confirme o recorte e a chamada do pacote oficial antes de calcular as métricas. [Definição oficial das chaves de PA](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/README.md#meta-labels)

| Subconjunto e recorte | Genuínos | Replays | Total |
| --- | ---: | ---: | ---: |
| `eval`, `notrim` | 94.068 | 627.264 | 721.332 |
| `progress`, `notrim` | 14.472 | 72.576 | 87.048 |
| `hidden`, `notrim` | 9.045 | 58.320 | 67.365 |
| `hidden`, `trim` | 9.045 | 58.320 | 67.365 |
| **Pacote completo** | **126.630** | **816.480** | **943.110** |

Fonte das contagens: agrupamento do `eval_2021_resumo.json` local por subconjunto, recorte e rótulo. Em PA 2021, `hidden/notrim` contém simulações e `hidden/trim` contém replays reais com recorte. Uma apresentação deve indicar explicitamente o subconjunto da métrica. [Descrição oficial, seção PA](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

Veja o exemplo `PA_E_1000001` da [galeria](02-espectrogramas.md). A chave tem `R3 M3 d4 r1 m1 s4 c4`. A sala e o microfone do ASV são `R3` e `M3`. O código `d4` descreve a distância entre o dispositivo de replay e o ASV nesse ataque. A sala e o microfone do atacante são `r1` e `m1`, o aparelho é `s4` e a categoria de distância até o locutor é `c4`. A mesma coluna `distancia_fonte_asv` precisa ser interpretada de acordo com a base e o tipo de tentativa.

## Conferência dos arquivos e relatórios

| Arquivo para cada partição | O que verificar |
| --- | --- |
| `*_resumo.json` | Compare `linhas_protocolo` com o total por classe. Confira `falhas`, `flacs_sem_protocolo` e `amostras_matrizes`. |
| `*_sem_protocolo.txt` | Contém os IDs de FLACs sem linha correspondente no protocolo escolhido. Mantenha-os separados até conhecer sua finalidade. |
| `*_falhas.txt` | Identifica registros esperados sem FLAC, arquivos de mapas ausentes, vazios ou incompatíveis na amostra. |
| `*.csv` | O carregador lê a coluna do tipo desejado e a classe numérica. Ao exportar escores, preserve o ID e a identificação da base e da partição. |

O conversor registra falhas por arquivo durante a geração. O catálogo faz outro controle: detecta IDs duplicados, rótulos inválidos, ausências e matrizes incompatíveis na amostra. O analisador verifica a coerência entre rótulo e número, a partição e os códigos de condição e replay de 2019. A amostra de dez gravações por partição cobre **40 gravações × 7 = 280 matrizes abertas** nesta execução. A checagem de existência e tamanho abrangeu todos os caminhos CM. Uma matriz corrompida fora da amostra ainda pode falhar durante a leitura.

Para os experimentos, reserve `ataque`, `rotulo`, `classe` e os metadados de sala para organização, supervisão e diagnóstico. Um campo de ataque vazio ou com hífen pode denunciar a classe. Uma rede que lesse esse campo poderia acertar sem analisar a fala.

[Voltar ao índice](README.md) · [Próximo capítulo: carregamento](05-tensorflow.md)
