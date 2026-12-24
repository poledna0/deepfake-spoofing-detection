# 09 · Como apresentar o projeto ao orientador

[Índice](README.md) · [Plano experimental](07-plano-experimental.md)

**Se a reunião for hoje**, use os cinco primeiros slides para mostrar o trabalho que já está pronto. Use os dois últimos para discutir o desenho do experimento. Os textos entre aspas são sugestões de fala. Pratique primeiro com eles e depois tente explicar usando apenas os títulos e as figuras.

## Roteiro de cinco minutos

### Slide 1 · Como alguém pode usar uma voz legítima em um ataque? (30 s)

**Mostre:** duas setas. Na primeira, pessoa → microfone. Na segunda, pessoa → gravador → alto-falante → microfone.

> Uma pessoa pode gravar a voz do usuário e reproduzi-la perto de um sistema de autenticação. O nosso detector vai analisar o som que chegou ao microfone para decidir se houve replay. A pergunta da pesquisa é se ele consegue fazer isso quando o ambiente muda.

**Transição:** “Para entender por que o ambiente importa, vamos acompanhar o caminho do som.” [Fundamentos](01-fundamentos.md)

### Slide 2 · Por que reservar ambientes para teste? (35 s)

**Mostre:** um exemplo com a mesma fala em uma sala pequena e em outra com mais reverberação. Identifique o desenho como ilustração.

> A sala e os aparelhos alteram a gravação. Um modelo pode aprender uma característica específica do ambiente em que treinou e falhar em outro local. Vamos estudar esse problema primeiro em condições controladas de 2019. Depois vamos medir a transferência para 2021, mantendo a avaliação externa separada das escolhas do modelo.

Se perguntarem sobre PA Real 2019, explique que é uma extensão separada e que sua obtenção continua pendente. [Bases e protocolo](07-plano-experimental.md)

### Slide 3 · Como mostramos a mesma gravação à rede? (45 s)

**Mostre:** [STFT](exemplos/PA_E_1000001_stft.png) e [Log-Mel](exemplos/PA_E_1000001_logmel.png) lado a lado, com o ID comum `PA_E_1000001`. Identifique o exemplo como replay. Desenhe setas de tempo e frequência fora das imagens, se ajudar na explicação.

> O tempo avança para a direita e os sons agudos ficam em cima. Na primeira figura calculamos a energia em frequências igualmente espaçadas. Na segunda, agrupamos essa energia em 40 bandas. Ambas descrevem a mesma tentativa de ataque. A comparação que planejamos vai testar que detalhes ajudam o detector a separar as duas classes.

Aponte a diferença na organização vertical. Esse exemplo ilustra como a entrada muda. Para demonstrar capacidade de detecção, teremos de calcular os erros em áudios rotulados das duas classes. [Galeria dos sete mapas](02-espectrogramas.md)

### Slide 4 · Por que há dois totais? (45 s)

**Mostre:** três linhas com letras grandes.

```text
1.184.166 FLACs processados  × 7 → 8.289.162 mapas gerados
   22.626 FLACs sem linha no protocolo CM → listados à parte
1.161.540 tentativas CM      × 7 → 8.130.780 caminhos de mapas nos CSVs
```

> Processamos todos os FLACs disponíveis. Depois cruzamos os identificadores com os protocolos oficiais de detecção. Alguns arquivos de desenvolvimento e avaliação de 2019 ficaram fora dos CSVs porque o protocolo CM utilizado não lhes atribuiu uma linha. Mantivemos esses arquivos separados. Conferimos a presença e o tamanho de todos os mapas catalogados e abrimos uma amostra em cada partição.

A geração de 8,29 milhões de mapas descreve o trabalho de pré-processamento. Uma experiência com STFT usa um caminho por áudio selecionado. [Conferência dos catálogos](04-catalogos.md)

### Slide 5 · O que descobrimos nos CSVs? (50 s)

**Mostre:** a tabela de [contagens por condição](07-plano-experimental.md) e, se houver tempo, a linha `train,aaa` de `condicoes_2019.csv`.

> As 27 combinações aparecem no treino, na validação e no teste de 2019. Os locutores são distintos entre essas partições. Portanto, trocar de partição traz outras pessoas, mas as categorias acústicas se repetem. Cada condição de treino tem 200 genuínos e 1.800 replays. Só responder “ataque” já acertaria 90% dos exemplos, rejeitando todas as gravações genuínas. Por isso precisamos medir separadamente os erros das duas classes.

**Transição:** “Como testar uma combinação acústica realmente ausente do treino?” Explique a proposta de reservar nove códigos, mantendo três ocorrências de cada nível por posição.

### Slide 6 · Como vamos descobrir se os especialistas ajudam? (55 s)

**Mostre:** uma linha ligando modelo individual → especialistas da mesma arquitetura → arquiteturas diferentes → mistura adaptativa.

> Primeiro mediremos o desempenho de uma rede individual. Depois treinaremos cópias da mesma arquitetura em condições diferentes e compararemos com cópias que variam apenas a inicialização. A terceira pergunta investiga se redes de arquiteturas diferentes cometem erros complementares. Na quarta, uma rede aprende quanto confiar em cada especialista para cada gravação. Vamos comparar esse método com a média simples dos mesmos especialistas.

Se precisar ilustrar o gate, use os [três escores fictícios](06-modelos-e-metricas.md). Avise que é uma conta para explicar o mecanismo. [Perguntas P1 a P4](07-plano-experimental.md)

### Slide 7 · O que falta decidir? (40 s)

**Mostre:** o desenho da reserva por condições e o primeiro modelo proposto.

> Até aqui concluímos a preparação e a análise descritiva. O próximo passo é fechar a divisão das condições, testar o carregamento na máquina de treino e obter a primeira medida de erro com STFT e ResNet50. Queremos definir agora qual teste traduz melhor o objetivo do projeto: uma combinação inédita ou um nível acústico inteiro que o modelo nunca viu?

**Para sair da reunião com uma decisão:** registrar quais dados serão excluídos de cada rodada, qual será o critério de seleção em desenvolvimento e quando a avaliação externa será aberta. [Exemplo de divisão](07-plano-experimental.md#como-separar-condições-antes-do-treino)

## Perguntas para ensaiar sem consultar o texto

<details>
<summary>O áudio de uma pessoa real pode ser um ataque?</summary>

Sim. Se alguém reproduz uma gravação daquela pessoa para enganar o sistema, o evento é replay. A origem humana da voz e a autenticidade da tentativa são aspectos diferentes.
</details>

<details>
<summary>Por que criar CSVs se já existem protocolos oficiais?</summary>

O protocolo fornece os rótulos. O CSV acrescenta caminhos para cada tipo, padroniza os campos e registra a classe numérica. Para mudar de STFT para Log-Mel, basta escolher outra coluna mantendo o mesmo identificador. Isso também permite saber quais áudios entraram em cada comparação.
</details>

<details>
<summary>Vinte e sete condições significam vinte e sete salas?</summary>

Uma condição de 2019 combina três categorias. Salas simuladas distintas podem compartilhar essas categorias. Uma conclusão sobre salas físicas requer identificadores próprios de sala. Em 2021, podemos agrupar por sala ASV e também examinar a sala do atacante separadamente.
</details>

<details>
<summary>Qual dos sete mapas é o melhor?</summary>

Ainda não medimos. Vamos começar com STFT para obter uma referência. Para comparar os mapas, manteremos fixas a arquitetura e a lista de gravações. A ordem dos [artigos](08-literatura.md) não estabelece um ranking dos nossos mapas.
</details>

<details>
<summary>Por que o modelo recebe três canais se o áudio é mono?</summary>

A rede pré-treinada proposta espera três canais. O carregador repete a mesma matriz nos três. O ganho de usar múltiplas representações precisa ser testado em outro experimento, com entradas que realmente contenham informações diferentes.
</details>

<details>
<summary>O que muda entre o multiview e o MoE?</summary>

Multiview explora descrições complementares do mesmo áudio, por exemplo a onda e o Log-Mel. MoE combina especialistas com pesos aprendidos para cada entrada. Podemos ter um classificador multiview como um dos especialistas, se houver evidência de ganho.
</details>

<details>
<summary>Por que não treinar logo com o PA 2021?</summary>

Queremos medir a transferência para uma base externa. Se usarmos as gravações de 2021 para escolher o modelo ou calibrar os pesos, teremos usado a base para desenvolver a solução. A proposta é fixar essas decisões com 2019 e avaliar o subconjunto externo definido no protocolo.
</details>

<details>
<summary>Como saber se a melhora veio da especialização ou do número de redes?</summary>

Compare conjuntos com o mesmo número de redes, orçamento de dados e regra de fusão. Em um conjunto, varie as condições de treino. No controle, varie as sementes mantendo a composição acústica. Reporte o resultado dos modelos individuais e a frequência com que eles erram juntos.
</details>

<details>
<summary>Quantos arquivos realmente foram validados?</summary>

Foram conferidos os caminhos e tamanhos dos sete mapas de todos os registros CM. A abertura e a checagem de chave, tipo e forma abrangeram dez gravações por partição. Já a leitura em lote com TensorFlow na máquina de destino é uma verificação pendente.
</details>

<details>
<summary>Já podemos dizer que o MoE melhorou a generalização?</summary>

Ainda precisamos treinar os especialistas, implementar o gate e comparar os escores em dados reservados. O que podemos demonstrar agora é a preparação dos exemplos, as contagens acústicas e o motivo de reservar condições.
</details>

## Demonstração ao vivo sem GPU

Com os CSVs de 2019 disponíveis e as dependências instaladas, abra um terminal na raiz do projeto:

```bash
python -m preparacao_dados.analisar_condicoes
```

Mostre a contagem de IDs e locutores em comum. Abra `preparacao_dados/saida/condicoes_2019.csv` e procure a linha de treino `aaa`. Aponte os 200 genuínos, os 1.800 ataques e a distribuição dos nove códigos. Termine mostrando o [plano](07-plano-experimental.md). Se a máquina da apresentação estiver sem os CSVs, use a tabela registrada no plano e os exemplos PNG incluídos no Git.

[Voltar ao índice](README.md)
