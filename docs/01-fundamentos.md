# Do primeiro espectrograma ao MoE no ASVspoof PA

[Índice](README.md) · [Roteiro de apresentação](09-apresentacao.md)

Este guia parte de uma pergunta simples. **O microfone captou uma pessoa falando naquele momento ou captou um aparelho reproduzindo uma gravação?** O objetivo do projeto é usar o áudio para distinguir essas duas situações.

## 1. O que é PA?

PA vem de *Physical Access*, ou acesso físico. Imagine alguém dizendo «bom dia» perto de um microfone. Isso é um exemplo de `bonafide`. Agora imagine alguém tocando uma gravação desse mesmo «bom dia» em uma caixa de som diante do microfone. Isso é um exemplo de `spoof` por **replay**. A voz original pode ser humana nos dois casos. O que muda é como o som chegou ao microfone. [Descrição oficial do PA 2021](https://zenodo.org/records/4834716)

No projeto, você vai encontrar três nomes de base. `2019-pa` é o PA simulado de 2019, que fornece treino e desenvolvimento para o protocolo original. `2019-pa-real` é a extensão de 2019 com gravações e replays feitos em três laboratórios. `2021-pa` é a base de avaliação de 2021, que inclui gravações em salas reais. As tabelas oficiais, chamadas de **protocolos** ou **chaves**, dizem qual é o rótulo de cada áudio. É por isso que as imagens guardam o mesmo nome do FLAC. [PA Real 2019](https://www.asvspoof.org/index2019.html) · [Pacote de avaliação de 2021](https://github.com/asvspoof-challenge/2021/tree/main/eval-package)

**Situação das bases.** O PA 2019 simulado e o PA 2021 já têm catálogos. A solicitação de acesso ao PA Real 2019 já foi enviada. Enquanto aguardamos a liberação, podemos definir as divisões de 2019 e implementar a primeira rede.

### O que o sistema precisa decidir?

Pense em duas perguntas feitas a uma fechadura por voz. O verificador automático de locutor (**ASV**) pergunta se a voz combina com a identidade declarada. A contramedida (**CM**) pergunta se a gravação apresenta sinais de ataque. Uma reprodução da voz do dono pode soar parecida o suficiente para passar pela primeira verificação. Aqui estudamos a segunda decisão. A tarefa é detecção de replay, mesmo quando a fala reproduzida foi gravada de uma pessoa de verdade.

| Situação | Caminho simplificado até o microfone ASV | Rótulo no projeto |
| --- | --- | --- |
| Fala genuína | Pessoa → sala → microfone | `bonafide` (0) |
| Replay | Pessoa → sala e microfone do atacante → gravação → alto-falante → sala e microfone do sistema | `spoof` (1) |

Um alto-falante pode atenuar certas frequências. Uma sala pode fazer parte da energia de uma sílaba persistir depois que a pessoa para de falar. Chamamos essa persistência de **reverberação**. A fala genuína também atravessa uma sala. Detectar reverberação, por si só, seria insuficiente para provar replay. O desafio é aprender diferenças que continuem úteis quando o ambiente muda. [Cenário PA de 2019, seção 4](https://www.asvspoof.org/asvspoof2019/asvspoof2019_evaluation_plan.pdf#page=5)

### O que pode dar errado ao mudar de ambiente?

Imagine um conjunto em que quase todos os ataques foram gravados numa sala com ventilador. Um modelo poderia associar o ruído do ventilador a replay. Ele acertaria em muitas gravações dessa sala e poderia rejeitar uma pessoa legítima em outra sala com ventilador. Esse exemplo é hipotético. A experiência de reservar ambientes serve justamente para investigar esse risco.

**Generalizar** é manter a capacidade de separar as classes em novos exemplos. Há três testes diferentes:

1. **Outro locutor na mesma categoria acústica.** A pessoa muda e a categoria já apareceu no treino.
2. **Outra combinação acústica.** Excluímos uma combinação de tamanho, reverberação e distância do treino e da escolha de configurações.
3. **Outra base.** Passamos de condições simuladas de 2019 para o protocolo externo de 2021. Vários fatores mudam juntos. Uma piora sozinha não identifica qual deles a causou.

A extensão PA Real 2019 ainda está pendente. O PA 2021 inclui subconjuntos de natureza diferente. O [dicionário dos catálogos](04-catalogos.md) explica quais linhas usar em cada avaliação.

## 2. O que o código já faz?

Um FLAC é um arquivo de áudio comprimido sem perdas. Depois de decodificado, obtemos uma sequência de valores de amplitude ao longo do tempo, a **forma de onda**. O **espectrograma** é uma imagem que mostra como o conteúdo do sinal muda ao longo do tempo. A horizontal representa o tempo. A vertical representa a frequência, dos sons mais graves embaixo aos mais agudos em cima. Nos mapas de potência, cores mais claras indicam mais energia naquela região da imagem. A STFT calcula isso olhando para pequenos trechos consecutivos do áudio. Cada trecho é chamado de **janela** e produz uma coluna. A escala logarítmica deixa energia forte e fraca visíveis na mesma imagem.

O conversor gera sete mapas a partir de cada FLAC. Você pode imaginar os mapas como sete maneiras de observar o mesmo «bom dia».

| Mapa | Como ler |
| --- | --- |
| `stft` | Mostra a energia ao longo de toda a faixa de frequência analisada. É a primeira imagem que eu usaria para treinar. |
| `stft_alta` | Mostra só a faixa de 4 a 8 kHz da STFT. Serve para testar se os detalhes mais agudos ajudam a detectar replay. |
| `logmel` | Agrupa as frequências em bandas Mel, uma escala relacionada à percepção humana, com mais detalhe nas frequências baixas. |
| `cqt` | Organiza as frequências musicalmente por oitavas, com janelas mais longas nas frequências baixas e mais curtas nas altas. |
| `multitaper` | Faz quatro medições de potência em cada trecho, com janelas de formatos diferentes, e calcula a média. |
| `lpc` | Estima o contorno geral do espectro. Ajuda a enxergar quais regiões estão mais fortes mesmo quando há muitos picos finos. |
| `group_delay` | Usa a **fase**, que descreve a posição da onda no seu ciclo. O atraso de grupo mede como a fase muda entre frequências. É uma maneira de procurar efeitos de propagação além da energia. |

Depois da conversão, os catálogos ligam cada mapa ao rótulo. O componente de aprendizado que falta implementar é um **classificador**, que aprende a associar imagens e rótulos e dá um escore de suspeita de replay para um áudio novo. Os comandos e os parâmetros de cada mapa estão no [manual do conversor](03-conversao.md).

## 3. Como uma matriz vira evidência para a pesquisa?

Considere a sequência de perguntas abaixo. As duas primeiras já podem ser respondidas com os catálogos. As duas últimas exigem treino e avaliação.

| Pergunta | Como responder |
| --- | --- |
| Qual é a classe correta? | Consultar a linha CM oficial correspondente ao áudio. |
| Quantos ataques existem em uma condição? | Agrupar as linhas rotuladas por condição e contar os ataques. |
| O sistema detectou esse ataque? | Comparar o escore previsto com um limiar fixado no desenvolvimento. |
| Ele generaliza? | Medir os erros em várias gravações, separando condições vistas, reservadas e bases externas. |

**Exemplo didático.** Se o classificador der 0,82 para replay e o limiar for 0,60, a tentativa será marcada como ataque. Se o protocolo disser `bonafide`, bloqueamos alguém legítimo. Se disser `spoof`, detectamos o replay. Os números são fictícios e um escore de 0,82 ainda precisa de calibração para ser interpretado como probabilidade confiável.

## Vocabulário para acompanhar o restante

| Termo | Como pensar nele no projeto |
| --- | --- |
| Protocolo CM | Lista oficial das tentativas e das respostas esperadas pelo detector. |
| Partição | Grupo de gravações com um papel definido, como treino ou validação. |
| Representação | Maneira de transformar a gravação em números para o modelo. |
| Característica aprendida | Padrão que a rede extrai da entrada durante o processamento. |
| Especialista | Classificador treinado com uma parte dos dados escolhida por um critério explícito. |
| Fusão | Regra que combina as saídas de vários modelos. |
| Gate | Rede que escolhe a influência de cada especialista para uma entrada. |
| Escore | Número usado para ordenar as gravações por suspeita de ataque. |
| Limiar | Corte que transforma o escore em uma decisão. |
| EER | Taxa de erro no ponto em que se equilibram as duas taxas de erro por classe. |

**Para verificar se entendeu:** por que uma gravação de uma pessoa de verdade pode receber classe 1? Porque o rótulo descreve a tentativa de acesso. Se o atacante reproduzir a gravação diante do microfone, a tentativa é replay.

[Continuar com os sete mapas](02-espectrogramas.md) · [Voltar ao índice](README.md)
