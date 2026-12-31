# 10 · Treino da P1 com ResNet50 e os sete espectrogramas

[Índice](README.md) · [Plano experimental](07-plano-experimental.md) · [Código do treino](../experimentos/p1_treino_2019/treinar.py)

**Pergunta deste piloto.** Quando apresentamos uma gravação de outra pessoa, em uma combinação acústica usada no treino, a rede consegue distinguir a voz genuína de uma reprodução? Essa primeira medida servirá de referência para investigar o que acontece quando mudamos também a acústica.

Os [resultados medidos](11-resultados-piloto.md) mostram as duas configurações e explicam o checkpoint, a parada antecipada e a redução da taxa.

Este capítulo descreve o piloto histórico com ResNet50 e seleção principal por EER. A rodada posterior compara também EfficientNet-B0 e usa min t-DCF como critério principal, preservando um checkpoint adicional por EER. Para reproduzir essa rodada, use o [protocolo de arquiteturas e seleção dupla](14-arquiteturas-e-selecao-dupla.md). Não misture os critérios ao comparar as tabelas das etapas.

## O que entra na rede

Imagine uma linha do CSV. O programa usa a coluna do mapa escolhido para abrir uma matriz e `classe` para conferir a resposta durante o aprendizado. O ID permite descobrir depois qual gravação produziu cada escore. Locutor, condição acústica e tipo de ataque entram nas conferências e nos relatórios. A rede recebe somente a imagem.

| Grupo 0 do PA 2019 | Genuínos | Replays | Uso |
| --- | ---: | ---: | --- |
| `train_2019.csv` filtrado | 3.600 | 32.400 | Atualizar os pesos |
| `dev_2019.csv` filtrado | 3.600 | 16.200 | Escolher a época com menor EER |
| `eval_2019_vistas.csv` | 12.060 | 77.760 | Medir depois o erro nas 18 condições conhecidas |
| `eval_2019_ineditas.csv` | 6.030 | 38.880 | Medir depois o erro nas nove condições reservadas |

O [treinador](../experimentos/p1_treino_2019/treinar.py) abre apenas as duas primeiras listas da rodada. Os grupos 0, 1 e 2 são alternativas de divisão. Comece pelo 0. Avaliar a transferência para PA 2021 e para a extensão PA Real 2019, cujo acesso foi solicitado, fica para depois das decisões experimentais. [Como geramos as listas](04-catalogos.md#p1-separar-as-condições-de-treino-e-teste)

## Rodar na máquina com GPU

### 1. Preparar os arquivos

Execute os comandos na raiz do repositório no Linux. Transfira `catalogos.tar.gz`, `SHA256SUMS` e os pacotes dos tipos escolhidos. Para comparar os sete, extraia os sete pacotes na mesma raiz. Siga o [guia de extração e configuração](05-tensorflow.md) para conferir os pacotes. O gerador da divisão também precisa do CSV de eval de 2019 para conferir a separação.

Copie o [exemplo de configuração da máquina](../experimentos/p1_treino_2019/config.exemplo.txt) na raiz do projeto. Use uma configuração local para cada servidor. A opção `-n` preserva uma cópia já existente.

```bash
cp -n experimentos/p1_treino_2019/config.exemplo.txt preparacao_dados/saida/gpu.txt
nvidia-smi
```

Em `preparacao_dados/saida/gpu.txt`, indique a raiz que contém as pastas dos mapas, a pasta dos catálogos originais e a parcela de GPU permitida para você. Se já tinha um arquivo com `[geral]`, acrescente a seção `[gpu]` uma única vez.

```ini
[geral]
espectrogramas = ../../pibic-espectrogramas
saida = .
asv_dev = asv-dev
formato = npz
tamanho = 224 224

[gpu]
indice = 0
memoria_gib = 10
tempo_ativo_pct = 70
pausa_ms = 0
```

Os caminhos relativos partem da pasta do `gpu.txt`. Se os NPZs estiverem em outro volume, coloque o caminho absoluto em `espectrogramas`. O treinador acrescenta `p1/grupo_0` à pasta de catálogos automaticamente.

### Como compartilhar a placa

O exemplo usa uma única placa e limita a alocação do TensorFlow a **10 GiB** (10.240 MiB). O driver e o contexto CUDA também consomem memória. Deixe margem entre o limite e a memória livre. Se o limite impedir o ajuste, diminua o lote para 16 ou 8 antes de negociar uma cota maior. Sem a seção `[gpu]`, a execução usa CPU. Com `--exigir-gpu`, o programa interrompe a execução se faltar a configuração ou a placa. [Limites de memória no TensorFlow](https://www.tensorflow.org/guide/gpu)

O índice começa em zero na lista visível ao processo. Se o agendador já reservou uma placa e tornou só ela visível, use `indice = 0`. Em uma sessão com as duas placas disponíveis, confira os identificadores antes do teste. [Ordem dos dispositivos CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
echo "${CUDA_VISIBLE_DEVICES-todas as placas disponíveis na sessão}"
```

Com `tempo_ativo_pct = 70`, um lote que levou 70 ms recebe 30 ms de descanso antes do próximo. A pausa vale para treino e validação. O programa mede o tempo do lote inteiro, incluindo leitura e processamento na CPU. O uso instantâneo em `nvidia-smi` pode chegar a 100%. Para uma cota de processamento no hardware, consulte a administração do laboratório. A opção `pausa_ms` define uma pausa mínima adicional à regra de proporção, usando o maior dos dois tempos. Configurações antigas sem `tempo_ativo_pct` mantêm a pausa fixa. [Recursos da NVIDIA](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)

### 2. Preparar o Python e validar a divisão

Exemplo para um ambiente virtual Linux com GPU NVIDIA. A instalação com o extra `and-cuda` instala as bibliotecas de usuário do TensorFlow. Confira a detecção da GPU dentro do ambiente que executará o treino. [Instalação oficial do TensorFlow](https://www.tensorflow.org/install/pip)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r preparacao_dados/requirements-tensorflow.txt 'tensorflow[and-cuda]>=2.16,<2.22'
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python -m preparacao_dados.dividir_condicoes --config preparacao_dados/saida/gpu.txt --grupo 0
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --grupo 0 --conferir
```

O último comando confere os CSVs mesmo em uma máquina sem os espectrogramas. Verifica os 18 códigos esperados, as contagens por classe em cada código, os rótulos, a correspondência entre ID e caminho e a separação de gravações e locutores. A saída esperada é **36.000** para train e **19.800** para dev. Se o grupo já foi gerado, pode pular o comando `dividir_condicoes`.

### 3. Conferir a transferência e testar com 64 áudios reais

Antes de comparar as sete entradas, confira os **390.600 NPZs** correspondentes a 55.800 áudios de treino e desenvolvimento. O programa abre cada arquivo e confere a chave do tipo escolhido, o formato `uint8` e as dimensões de 224 × 224. A conferência usa CPU.

```bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --grupo 0 --conferir-npz --tipos todos
```

Ao final, procure `0 falhas`. O programa imprime o caminho de `conferencia.csv` e retorna erro se houver arquivos ausentes, ilegíveis ou incompatíveis. A leitura continua após cada falha para listar todos os IDs afetados. Se houver muitos arquivos ausentes, confira primeiro se `espectrogramas` aponta para a pasta que contém `stft/`. Confira também a soma do pacote no [guia de transferência](05-tensorflow.md). Se o pacote estiver íntegro, recupere os arquivos indicados e repita a conferência.

Uma matriz inteiramente constante recebe um aviso. Compare o áudio correspondente com o mapa para investigar silêncio ou erro na origem. A conferência estrutural sozinha não identifica uma matriz válida copiada por engano para o ID de outro áudio.

Se só transferiu a STFT, use `--conferir-npz --tipos stft` para os 55.800 arquivos do piloto. Para conferir uma transferência integral dos sete pacotes e das quatro partições, use o comando abaixo. O escopo completo inclui **8.289.162 arquivos** e pode levar horas. Ele usa os CSVs originais e os quatro resumos JSON. As partições de teste entram somente na checagem dos arquivos.

```bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --conferir-acervo --tipos todos
```

Há 22.626 áudios de 2019 fora do protocolo CM. O programa usa as listas `*_sem_protocolo.txt` se estiverem disponíveis. Caso contrário, procura os nomes adicionais nas pastas dos mapas e compara a quantidade com o resumo. Se um ID sumiu de todos os mapas, copie a lista original da partição do servidor de origem para a pasta dos CSVs. Esses extras ficam fora do treino.

Em seguida, execute o teste rápido na GPU.

```bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --grupo 0 --tipos stft --teste-rapido --exigir-gpu --lote 32
```

Na primeira execução, o Keras baixa os pesos ImageNet da ResNet50. O teste sorteia 16 exemplos de cada classe por partição e executa uma época por fase. Confira se aparecem as fases `cabeca` e `ajuste` e se o programa salva `melhor.keras`. As métricas dessa amostra servem apenas para conferir o funcionamento. A conferência de tipo, chave e dimensões acontece ao abrir cada NPZ. Um arquivo ausente ou incompatível interrompe a execução.

Abra outro terminal no mesmo servidor e acompanhe `watch -n 2 nvidia-smi`. Confira o PID do processo de treino e a memória dele. Os outros processos podem continuar ocupando a placa depois que o seu terminar. Em caso de falta de memória, repita com `--lote 16` e registre o valor para as comparações.

### 4. Rodar a comparação completa no grupo 0

```bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --grupo 0 --exigir-gpu --tipos todos --lote 32 --semente 42
```

Cada época percorre 1.125 lotes de treino e 619 de desenvolvimento com lote 32. O último lote de desenvolvimento tem 24 áudios. O programa registra os segundos de treino e validação separadamente. Para estimar o tempo restante, some os tempos de uma época estabilizada e multiplique pelas épocas restantes da mesma fase. A primeira época inclui a preparação da rede. O ajuste libera mais pesos e pode levar mais tempo. A parada antecipada pode reduzir o número de épocas.

### Como comparar os sete mapas

O comando com `--tipos todos` executa sete treinos independentes, um após o outro. Cada processo lê a coluna e a chave NPZ do tipo escolhido e começa com os pesos ImageNet. Os IDs, a divisão, os rótulos e a semente são os mesmos. Cada processo grava sua própria pasta com o modelo e as métricas. Quando o processo termina, o sistema libera o contexto de GPU antes de iniciar a próxima rede. Uma falha interrompe a fila e preserva os resultados anteriores.

Para um único mapa, use `--tipos stft`. Para selecionar alguns, liste os nomes separados por espaços. Consulte `python -m experimentos.p1_treino_2019 --help` para ver os nomes aceitos. O treino padrão usa STFT. Com `--teste-rapido --tipos todos`, cada modelo passa pelas duas fases usando os mesmos 64 IDs com lote 32. O teste rápido cobre uma amostra reduzida. Registre o EER de desenvolvimento do treino completo para comparar as entradas. Os testes externos continuam reservados.

## O que o programa aprende

As configurações históricas abaixo usaram ResNet50 e seleção por EER. A [nova rodada de arquiteturas](14-arquiteturas-e-selecao-dupla.md) introduz EfficientNet-B0, seleção principal por min t-DCF e dois checkpoints independentes. Use --arquitetura e --criterio explicitamente para reproduzir cada protocolo.

### Rodada com ajuste completo

A primeira rodada liberou somente o bloco conv5 da ResNet50. Para investigar a diferença em relação aos modelos antigos, a segunda configuração libera todas as convoluções, mantém as camadas BatchNormalization congeladas e permite até 40 épocas de ajuste. Ela mantém os mesmos IDs do grupo 0, a semente 42 e as métricas oficiais. A taxa começa em 0,00003 e cai pela metade após três épocas sem melhora no EER de desenvolvimento. Dez épocas sem melhora encerram a fase. O primeiro treino usa CQT, depois os demais tipos.

```bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --grupo 0 --tipos cqt --exigir-gpu --lote 32 --ajuste completo --taxa-ajuste 0.00003 --epocas-ajuste 40 --paciencia 10 --saida experimentos/saida/grupo_0/ajuste-completo-cqt
```

Use pastas novas para preservar a rodada inicial. O maior orçamento e a adaptação das convoluções podem melhorar a validação, com aumento do custo e da memória. O teste rápido precisa passar com lote 32 antes do treino completo. O arquivo selecionado continua sendo o de menor EER das duas fases. Se uma nova configuração perder para a referência, registre a comparação e mantenha a referência como candidata. Comparar escolhas de arquitetura ou entrada usando somente desenvolvimento. A avaliação de teste requer congelar essas escolhas.

O teste local `python -m experimentos.p1_treino_2019.testar_fluxo --ajuste completo` exercita as duas fases, o salvamento e a reprodução dos escores com matrizes sintéticas.

1. **Preparar o mapa escolhido.** Cada matriz de 224 × 224 tem um canal. O leitor coloca as frequências altas no topo e repete o canal três vezes. A entrada do modelo continua em 0–255. Dentro dele, o pré-processamento da ResNet aplica a transformação esperada pelos pesos ImageNet. [Documentação da ResNet](https://keras.io/api/applications/resnet/)
2. **Treinar a saída.** A ResNet50 começa congelada. Ela resume o mapa em 2.048 valores. Durante o treino, o dropout desativa aleatoriamente 30% dessas entradas. Uma camada aprende a dar um escore alto para replay. Usamos Adam com taxa 0,001 por até cinco épocas.
3. **Compensar o desequilíbrio.** Para cada classe, usamos o peso `total / (2 × quantidade da classe)`. Uma gravação genuína recebe cerca de 5,56 e um replay recebe 0,56. Assim as duas classes têm o mesmo peso total na perda de treino. A validação mantém a distribuição original.
4. **Ajustar a parte final.** Reabrimos a melhor época da primeira fase e liberamos o estágio `conv5`. As camadas de normalização por lote ficam congeladas. Adam usa taxa 0,00001 por até dez épocas. A ideia é adaptar filtros mais próximos da saída sem alterar de uma vez toda a rede pré-treinada. [Transferência no Keras](https://keras.io/guides/transfer_learning/)
5. **Escolher uma época.** Ao fim de cada época, calculamos os escores de todo o desenvolvimento na ordem do CSV. O menor EER agregado entre as duas fases vence. Em caso de empate, fica a primeira época que atingiu o valor. Três épocas consecutivas sem melhora encerram a fase. Se o ajuste piorar o resultado, o arquivo continua com o melhor modelo da primeira fase.

Os parâmetros são uma configuração piloto. Para alterar a duração, use `--epocas-cabeca`, `--epocas-ajuste` e `--paciencia`. Com `--epocas-ajuste 0`, só a camada de classificação aprende. A semente controla os sorteios, a inicialização e o embaralhamento. Variações de hardware e bibliotecas podem alterar a execução.

## Como ler o resultado

O programa cria uma pasta nova em `experimentos/saida/grupo_0/`. Os nomes começam com `teste_` ou `treino_` e incluem data e hora. Também é possível definir um diretório novo com `--saida`. Uma pasta já existente impede sobrescrita.

| Arquivo | O que procurar |
| --- | --- |
| `config.json` | Semente, pesos das classes, versões, dispositivos, taxas, tamanho do lote e SHA-256 dos CSVs de origem. O campo `commit` registra o HEAD quando o Git está disponível. Para reproduzir a versão exata, confira se `git status --short` está vazio antes de treinar. |
| `historico.csv` | Fase, época, perda ponderada de treino, EER, AUC e tempos de treino e desenvolvimento em segundos, excluindo a gravação do modelo. A época recomeça em 1 na segunda fase. |
| `melhor.keras` | Rede completa da melhor época, incluindo o pré-processamento da ResNet. Para recarregar, use `tf.keras.models.load_model(caminho, compile=False)` com os tensores produzidos pelo carregador. |
| `melhor.json` | Fase e época escolhidas, EER agregado, AUC e, no treino completo, média e desvio padrão populacional dos EERs por condição. |
| `escores_dev.csv` | Uma linha por ID com locutor, condição, ataque, rótulo e os dois sentidos do escore da melhor época. |
| `condicoes_dev.csv` | No treino completo, EER e AUC por condição com as duas contagens de classe. Procure as condições de maior erro. |

**Exemplo inventado.** Se `eer` vale `0.08` no JSON, leia 8%. Se o pior código tem `0.17`, naquela condição o erro chegou a 17%. O desenvolvimento reúne condições que participaram do treino. Ainda precisamos medir separadamente o desempenho nas nove combinações reservadas para responder à pergunta de generalização.

### Sentido dos escores e cálculo do erro

O classificador dá valores altos a ataques. O adaptador troca o sinal do logit para que o avaliador receba valores altos para gravações genuínas. A AUC continua usando replay como classe positiva. O EER de seleção e os EERs por condição usam `compute_eer` do ASVspoof 2019, que seleciona o ponto discreto de menor diferença entre as taxas de erro. Empates e curvas com poucos exemplos podem produzir resultados diferentes da interpolação usada antes. [Adaptador](../experimentos/comum/avaliador_2019.py) · [Pacote oficial Python v1](https://www.asvspoof.org/index2019.html)

O **min t-DCF normalizado** mede o custo mínimo de combinar o detector com um verificador de locutor fixo. Quanto menor, melhor. A cada época salvamos `min_tdcf` no histórico de desenvolvimento e mantemos o menor EER como critério de seleção. O resumo por condição traz EER e AUC. Para o treino completo, configure `asv_dev` na seção `[geral]` do arquivo local. O caminho é relativo ao arquivo de configuração e deve conter as duas entradas originais da distribuição ASVspoof 2019 PA.

- `ASVspoof2019.PA.asv.dev.gi.trl.txt` da pasta de protocolos ASV.
- `ASVspoof2019.PA.asv.dev.gi.trl.scores.txt` da pasta de escores ASV.

O programa confere as duas somas SHA-256 e o alinhamento linha a linha das 41.040 tentativas ASV. A rodada exclui os mesmos nove códigos acústicos reservados da referência ASV e da validação do detector. As funções oficiais `compute_eer` e `obtain_asv_error_rates` fixam as taxas do verificador. A função `compute_tDCF` usa os custos do exemplo de 2019. O mínimo da curva é o valor reportado. Os resultados são do piloto filtrado de desenvolvimento. O protocolo do desafio completo usa outras listas. A avaliação de 2021 fica reservada para depois do fechamento das decisões.

Rode `python -m experimentos.comum.avaliador_2019` para baixar e conferir o pacote original antes de trabalhar sem internet. A primeira medição também faz essa preparação automaticamente. O arquivo fica em `experimentos/saida/tdcf2019.zip`. O teste de regressão usa o exemplo incluído no próprio pacote (EER de 4,670108% e min t-DCF de 0,110498). Esses números são da demonstração distribuída pelos organizadores. O teste sintético local sem ASV calcula somente EER e AUC.

## Conferir a implementação sem transferir os NPZs

```bash
python -m unittest discover -s experimentos -v
python -m experimentos.p1_treino_2019.testar_fluxo
```

O primeiro comando testa as métricas, a orientação da matriz e o relatório para arquivos ausentes, truncados, incompatíveis e constantes. O segundo usa os CSVs locais do grupo 0, pesos ImageNet e 32 matrizes sintéticas temporárias. Ele treina as duas fases, recarrega o modelo salvo, confere a ordem dos IDs, reproduz os escores e verifica a seleção pelo menor EER. Os arquivos temporários são removidos ao terminar. Esse teste verifica a implementação em uma máquina sem o pacote STFT. A qualidade do detector será medida com os dados reais.

[Voltar ao índice](README.md) · [Entender EER e AUC](06-modelos-e-metricas.md) · [Próximas comparações](07-plano-experimental.md)
