# Como continuar o projeto em outra sessão

[Índice](README.md) · [Linha do tempo](12-linha-do-tempo.md) · [Organização do código](../experimentos/README.md)

Registro de passagem atualizado em 30/12/2026, após o commit de reorganização d1036ef. Consulte os arquivos e os logs antes de interpretar este registro como estado atual do servidor.

## Objetivo e preferências do usuário

Henrique é iniciante e precisa entender as decisões para apresentar o trabalho no relatório PIBIC. Explique cada experimento pela pergunta, motivo, protocolo, resultado e próxima decisão. Mantenha documentação em português, com uma linha do tempo, exemplos e tabelas reproduzíveis.

O orientador propôs P1 para modelos individuais e generalização acústica, P2 para ensembles homogêneos, P3 para ensembles heterogêneos e P4 para Mixture of Experts. A ideia adicional aprovada é testar waveform e Log-Mel com fusão e atenção. O [plano experimental](07-plano-experimental.md) detalha as comparações e seus controles.

O usuário pediu commits em português diretamente na main, com sua autoria. Confira o autor no histórico e o estado do Git antes de publicar alterações autorizadas. Use pastas novas para cada etapa e preserve os artefatos medidos.

## O que já foi concluído

- Geramos sete representações em NPZ uint8 de 224 × 224, com os nomes oficiais preservados. A galeria, os parâmetros e as limitações estão no [capítulo dos mapas](02-espectrogramas.md).
- Os protocolos geraram CSVs com uma gravação por linha e metadados para filtragem.
- Criamos três divisões piloto. O grupo 0 usa 18 combinações acústicas para treino e desenvolvimento e reserva nove para testar combinações inéditas.
- A primeira rodada ResNet50 ajustou apenas o bloco conv5 e concluiu os sete tipos.
- A segunda rodada ajustou todas as convoluções, manteve BatchNormalization congelada e ampliou o orçamento. Os sete modelos melhoraram em desenvolvimento. CQT chegou a 1,8657% de EER, Log-Mel a 2,6960% e multitaper a 2,7809%.
- As métricas foram reproduzidas com o avaliador oficial de 2019 e os escores salvos. A [tabela completa](11-resultados-piloto.md) e o [CSV agregado](resultados/p1-grupo0-comparacao.csv) estão versionados.
- O código foi organizado em componentes comuns, treino, generalização e testes. Após a reorganização, 23 testes passaram localmente, além do treino sintético com ajuste completo.

O PA 2019 utilizado é o simulado do desafio. O acesso à extensão PA Real 2019 foi solicitado e continua registrado como pendente. O PA 2021 permanece reservado para a avaliação externa após fechar as escolhas experimentais.

## Etapa atual e próximo trabalho

Iniciamos a avaliação dos sete checkpoints da segunda rodada nas duas listas de teste de 2019. Cada modelo recebe os mesmos 89.820 áudios em condições vistas e 44.910 em combinações inéditas. O protocolo e os comandos estão no [capítulo de generalização](13-generalizacao-2019.md).

O próximo agente deve consultar a sessão e os logs da avaliação, verificar os sete arquivos de conclusão e reproduzir as métricas a partir dos escores. Depois deve atualizar o capítulo 13, o registro de resultados e as tabelas agregadas no Git, identificando o que foi confirmado no servidor.

Até a última consulta registrada, a fila estava ativa e a STFT havia iniciado a inferência. O resultado dessa etapa ainda não foi documentado. A conclusão precisa ser verificada ao vivo.

Após essa avaliação, discutir repetição com outras sementes e grupos e comparação entre arquiteturas. Ajustes feitos em resposta aos resultados de teste precisam ser identificados como decisões influenciadas pelo teste. O desenvolvimento define os checkpoints. Os resultados externos medem a transferência.

## Servidores, contas e arquivos

| Local | Finalidade e caminhos |
| --- | --- |
| capvaresca, conta henrique | Servidor de origem. Pacotes sob ~/raid/pibic-espectrogramas/transferencia/. Dataset original sob ~/2627PIBIC/dataset/2019COMPLETO/. |
| Configuração SSH no capvaresca | O alias serra2 usa a conta hpoledna e ProxyJump pelo alias macalan. Consulte a configuração disponível na sessão. |
| serra2, conta hpoledna | Servidor com duas RTX A5000 compartilhadas. Home /home/hpoledna. |
| ~/deepfake-spoofing-detection/ no serra2 | Checkout usado pelos processos. Ambiente isolado em .venv/. |
| ~/transferencia-837c536/ no serra2 | Nove pacotes e SHA256SUMS transferidos. |
| ~/piloto-p1-837c536/ no serra2 | Mapas extraídos, catálogos, treinos, referência ASV e logs das duas rodadas. |
| ~/p1-generalizacao-2019-3012/ no serra2 | Configuração, script, log e resultados da etapa atual. |

Os checkpoints e escores individuais ficam no servidor. O Git contém código, protocolo e tabelas agregadas. Outra sessão consegue estudar o projeto com a documentação, mas precisa de acesso ao servidor para consultar os dados e confirmar novas conclusões.

## Como restabelecer acesso

O acesso local ao capvaresca foi autorizado com chaves públicas temporárias, normalmente com validade de duas horas. O agente deve testar uma autorização existente antes de concluir que ela expirou. Se for necessário renovar, gerar uma chave exclusiva, mostrar apenas sua parte pública e pedir ao usuário que a autorize no capvaresca.

A chave da universidade fica no capvaresca e requer frase secreta. O fluxo usado foi criar um tmux com ssh-agent no capvaresca e pedir ao usuário para digitar a frase no próprio terminal. A sessão mais recente tinha nome p1-resultados-3012. O agente usou o SSH_AUTH_SOCK daquele agente para chegar ao serra2 através do alias existente.

As credenciais e frases secretas permanecem nos servidores e nos terminais do usuário. Acesso de outra sessão depende de autenticação vigente. Logs e documentos do repositório não substituem essa autenticação.

## Cuidados da execução atual

A GPU é compartilhada. A avaliação usa somente a GPU 0, com teto de 8 GiB de alocação do TensorFlow, lote 32 e tempo ativo alvo de 70%. O ponto de referência ASV do eval é comum aos dois subconjuntos e aos sete modelos. O limiar operacional de cada detector foi fixado no desenvolvimento. O manifesto registra esses detalhes.

Antes de iniciar trabalho adicional na GPU, consultar nvidia-smi. A pausa proporcional limita o ritmo dos lotes, com picos de utilização ainda possíveis. Cada modelo roda em um processo separado.

O checkout do serra2 permanece na versão usada para iniciar a avaliação, bac7408. A main recebeu depois documentação e a reorganização d1036ef. **Espere a fila encerrar antes de atualizar esse checkout**, porque os próximos subprocessos importam os arquivos disponíveis ali. Uma versão diferente pode ser consultada em outra cópia isolada.

O manifesto original com teto de 10 GiB foi interrompido antes da inferência e preservado em preparacao-10g/. O manifesto efetivo fica em resultados/ e usa teto de 8 GiB.

## Primeira conferência no serra2

Os comandos abaixo consultam o estado. Confira o manifesto e os logs antes de retomar qualquer execução.

~~~bash
cd ~/p1-generalizacao-2019-3012
tmux has-session -t p1-generalizacao-2019
tail -n 30 execucao.log
cat resultados/concluido.json
cat resultados/comparacao.csv
nvidia-smi
~~~

Se a fila terminou, a sessão tmux pode já ter desaparecido. Nesse caso, a confirmação vem dos arquivos e dos registros finais. Cada pasta de tipo deve conter escores_vistas.csv, escores_ineditas.csv, metricas_vistas.json, metricas_ineditas.json e concluido.json. A raiz terá comparacao.csv, condicoes.csv e concluido.json.

Se um modelo falhou, diagnosticar pelo log. O [guia da etapa](../experimentos/p1_generalizacao_2019/README.md) explica a retomada e as pastas parciais. Preserve a execução anterior e registre qualquer repetição.

## Mapa de leitura

1. Este arquivo mostra o estado e o próximo trabalho.
2. A [linha do tempo](12-linha-do-tempo.md) explica a sequência das decisões.
3. O [plano P1–P4](07-plano-experimental.md) mostra as perguntas e os controles.
4. Os [resultados de desenvolvimento](11-resultados-piloto.md) registram as duas rodadas já verificadas.
5. O [protocolo da avaliação atual](13-generalizacao-2019.md) define a inferência e a interpretação das métricas.
6. O [README do código](../experimentos/README.md) explica imports, configurações, caminhos e testes.

Mantenha esta passagem atualizada quando houver mudança de etapa, conclusão de execução ou alteração dos caminhos do servidor. Registre a data, a fonte da confirmação e os próximos passos que ficaram pendentes.
