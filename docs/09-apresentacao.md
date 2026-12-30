# 09 · Como apresentar o projeto ao orientador

[Índice](README.md) · [Plano experimental](07-plano-experimental.md)

**Para a reunião:** os slides 1 e 2 apresentam o problema, o slide 3 explica a ideia híbrida, os slides 4 e 5 mostram os dados já preparados e os dois últimos organizam as perguntas e os próximos passos. Pratique primeiro com as falas e depois tente explicar usando só os títulos e as figuras.

## Roteiro de cinco minutos

### Slide 1 · Como alguém pode usar uma voz legítima em um ataque? (30 s)

**Mostre:** duas setas. Na primeira, pessoa → microfone. Na segunda, pessoa → gravador → alto-falante → microfone.

> Uma pessoa pode gravar a voz do usuário e reproduzi-la perto de um sistema de autenticação. O nosso detector vai analisar o som que chegou ao microfone para decidir se houve replay. A pergunta da pesquisa é se ele consegue fazer isso quando o ambiente muda.

**Transição:** “Para entender por que o ambiente importa, vamos acompanhar o caminho do som.” [Fundamentos](01-fundamentos.md)

### Slide 2 · Por que reservar ambientes para teste? (35 s)

**Mostre:** um exemplo com a mesma fala em uma sala pequena e em outra com mais reverberação. Identifique o desenho como ilustração.

> A sala e os aparelhos alteram a gravação. Um modelo pode aprender uma característica específica do ambiente em que treinou e falhar em outro local. Vamos estudar esse problema primeiro em condições controladas de 2019. Depois vamos medir a transferência para 2021, mantendo a avaliação externa separada das escolhas do modelo.

Se perguntarem sobre o PA Real 2019, diga que já enviamos a solicitação e aguardamos a liberação da extensão. O PA 2019 usado nos catálogos atuais é o simulado. [Bases e protocolo](07-plano-experimental.md)

### Slide 3 · Como mostramos a mesma gravação à rede? (45 s)

**Mostre:** o [Log-Mel do replay de exemplo](exemplos/PA_E_1000001_logmel.png) e o [desenho dos dois ramos](06-modelos-e-metricas.md#da-gravação-à-decisão). Aponte onde as duas entradas se juntam.

> Uma parte da rede vai receber as amostras do som. Outra vai observar o mesmo trecho pelo Log-Mel, que resume a energia em bandas. Imagine uma alteração nos agudos no começo e uma reverberação diferente no fim. A autoatenção permite relacionar esses momentos. Minha proposta é testar primeiro cada entrada sozinha, depois as duas juntas e, por último, acrescentar a atenção. Assim vamos medir se combinar as entradas ajuda e se a atenção traz um ganho adicional.

**Se perguntarem pela inspiração:** o [artigo de Huang e Pun](https://arxiv.org/pdf/2401.05614) motivou a ideia. O orientador concordou em testá-la dentro de P1. Esse exemplo de pistas é hipotético. Ainda vamos implementar a rede e medir seu desempenho.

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

**Mostre:** uma linha com quatro etapas. Modelo individual → grupo com a mesma arquitetura → grupo com arquiteturas diferentes → mistura adaptativa.

> A primeira pergunta é qual modelo resiste melhor à mudança de ambiente. Na segunda, vamos treinar redes da mesma arquitetura em condições diferentes, em grupos de 3, 5, 7 e 9. Vamos comparar a maioria dos votos com a média das probabilidades. Na terceira, trocaremos as arquiteturas para descobrir se elas se ajudam nos áudios difíceis. Na quarta, congelaremos os especialistas e treinaremos uma rede para escolher o peso de cada um a cada gravação. Se ela sempre escolher o mesmo especialista, precisamos entender por quê.

Use o [exemplo dos três escores fictícios](06-modelos-e-metricas.md) para ilustrar o gate. Explique como vamos controlar a quantidade de dados se perguntarem sobre o número de redes. [Perguntas P1 a P4](07-plano-experimental.md)

### Slide 7 · O que falta decidir? (40 s)

**Mostre:** os próximos passos. Marque “acesso solicitado” ao lado de PA Real 2019 e “teste externo reservado” ao lado de PA 2021.

> Concluímos a preparação, as três divisões piloto e o primeiro treino dos sete mapas. Com a mesma ResNet50 e o grupo 0, a CQT teve EER de 4,33%. Liberando todas as convoluções e ampliando o ajuste, todos os sete modelos melhoraram. A CQT chegou a 1,87%, o Log-Mel a 2,70% e o multitaper a 2,78%. Esses números são da validação. Ainda precisamos escolher as configurações e medir a generalização nas combinações acústicas reservadas. [Resultados e explicação do treino](11-resultados-piloto.md)

**Para sair da reunião com uma decisão:** registrar quais dados serão excluídos de cada rodada, qual será o critério de seleção em desenvolvimento e quando a avaliação externa será aberta. [Exemplo de divisão](07-plano-experimental.md#como-separar-condições-antes-do-treino)

### Três decisões para levar ao orientador

1. Podemos testar combinações inéditas e categorias inteiras reservadas em rodadas separadas? Que metadado permite afirmar que uma sala é de fato inédita?
2. Vamos usar a categoria de qualidade do dispositivo de replay para a primeira comparação de dificuldade ou o orientador tem outra classificação em mente?
3. A reserva do PA Real 2019 como avaliação separada, quando o acesso for liberado, atende à proposta? Mantemos o PA 2021 exclusivo para a avaliação externa de todos os modelos já definidos.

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

Foram conferidos os caminhos e tamanhos dos sete mapas de todos os registros CM. A abertura e a checagem de chave, tipo e forma abrangeram dez gravações por partição. No serra2, os 390.600 NPZs usados na rodada de treino e desenvolvimento dos sete tipos foram abertos sem falhas, e os sete treinos da primeira rodada concluíram. A extração e as verificações ficam registradas junto aos arquivos no servidor.
</details>

<details>
<summary>Já podemos dizer que o MoE melhorou a generalização?</summary>

Ainda precisamos treinar os especialistas, implementar o gate e comparar os escores em dados reservados. O que podemos demonstrar agora é a preparação dos exemplos, as contagens acústicas e o motivo de reservar condições.
</details>

<details>
<summary>A ideia de autoatenção é sua ou do artigo?</summary>

O artigo de Huang e Pun motivou a representação híbrida. Minha proposta ao orientador foi investigar se essa complementaridade melhora a generalização no nosso protocolo. A contribuição que podemos testar envolve comparar os ramos isolados, a fusão simples e a atenção em condições reservadas e na transferência entre bases. O resultado só será conhecido depois da avaliação.
</details>

<details>
<summary>Se forma de onda e Log-Mel vêm do mesmo áudio, por que usar os dois?</summary>

As 40 bandas resumem a potência do sinal. Detalhes finos dentro da banda e informações de fase podem se perder. A forma de onda permite aprender filtros diretamente das amostras. O benefício depende daquilo que os dois ramos aprendem e precisa compensar o custo adicional.
</details>

<details>
<summary>Como assegurar que estamos testando generalização cross-dataset?</summary>

Vamos fechar as decisões de P1 a P4 com 2019. Em seguida, avaliaremos os modelos congelados no subconjunto oficial escolhido de 2021. O resultado de 2021 não poderá decidir qual especialista, peso, limiar ou hiperparâmetro vamos usar nas outras etapas.
</details>

<details>
<summary>O que é expert collapse e como vocês vão detectá-lo?</summary>

O gate pode concentrar quase toda a influência em uma única rede para qualquer entrada. Vamos medir os pesos médios, contar quantas vezes cada especialista recebe o maior peso e separar as contagens por ambiente. Vamos comparar o MoE também com esse especialista sozinho e com a média dos mesmos modelos.
</details>

<details>
<summary>Como saber se o modelo aprendeu a dificuldade acústica?</summary>

Precisamos definir o fator antes da avaliação. Podemos, por exemplo, reservar uma categoria de qualidade de reprodução de 2019 e estudar a mudança de erro. Depois, examinar os pesos do gate por condição. Uma relação estatística entre pesos e condições pode sugerir especialização, mas sozinha não demonstra o mecanismo aprendido.
</details>

<details>
<summary>Os dois testes avaliam pessoas diferentes?</summary>

Em relação ao treino e desenvolvimento de 2019, sim. Entre os testes, encontramos os mesmos 67 IDs de locutor no PA 2019 Eval e no subconjunto oficial eval do PA 2021. A comparação entre edições mede transferência para outra base com identidades compartilhadas entre essas duas avaliações. [Ver a conferência](04-catalogos.md#quem-fala-em-que-ambiente-e-o-que-ficou-de-fora)
</details>

## Demonstração ao vivo sem GPU

Com os CSVs de 2019 disponíveis e as dependências instaladas, abra um terminal na raiz do projeto:

```bash
python -m preparacao_dados.analisar_condicoes
```

Mostre a contagem de IDs e locutores em comum. Abra `preparacao_dados/saida/condicoes_2019.csv` e procure a linha de treino `aaa`. Aponte os 200 genuínos, os 1.800 ataques e a distribuição dos nove códigos. Termine mostrando o [plano](07-plano-experimental.md). Se a máquina da apresentação estiver sem os CSVs, use a tabela registrada no plano e os exemplos PNG incluídos no Git.

[Voltar ao índice](README.md)
