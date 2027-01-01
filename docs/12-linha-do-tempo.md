# Linha do tempo e decisões experimentais

[Índice](README.md) · [Plano do orientador](07-plano-experimental.md) · [Organização do código](../experimentos/README.md)

Este documento encadeia as perguntas. Cada etapa registra por que foi feita, o que foi fixado, o resultado e a próxima decisão. Resultados numéricos só são adicionados após a execução e a conferência dos arquivos.

## 1. Construção do acervo

**Objetivo.** Entregar a mesma gravação em sete representações para investigar entradas complementares na detecção de replay.

Geramos STFT, STFT de banda alta, multitaper, LPC, atraso de grupo, Log-Mel e CQT. Cada NPZ tem uma matriz uint8 de 224 × 224 e mantém o ID oficial. Os catálogos ligam cada gravação ao rótulo, ao locutor e à condição acústica. Os nomes permitem reutilizar os protocolos oficiais. A conclusão da geração foi informada pelo usuário e registrada no [plano](07-plano-experimental.md). Os [limites do redimensionamento](02-espectrogramas.md) acompanham a análise.

## 2. Definição da rodada piloto

**Objetivo.** Reservar combinações acústicas para avaliar generalização.

O grupo 0 exclui nove das 27 combinações de treino e desenvolvimento. Restam 36.000 gravações de treino e 19.800 de desenvolvimento, com locutores distintos. O eval de 2019 foi separado em 89.820 tentativas com códigos vistos e 44.910 com códigos reservados. O código acústico corresponde a uma categoria combinada, e os detalhes físicos das simulações podem variar dentro dela.

**Decisão.** Usar somente treino e desenvolvimento para ajustar os modelos. PA 2021 fica para a avaliação externa após o fechamento do protocolo.

## 3. Primeira rodada de modelos individuais

**Concluída em 29/12/2026.** Comparar os sete mapas com a mesma ResNet50, grupo 0 e semente 42.

A rede começou com pesos ImageNet. Treinamos a saída e ajustamos o bloco conv5. A CQT teve o menor EER de desenvolvimento, 4,33%. O [registro completo](11-resultados-piloto.md) contém as sete entradas. Esta etapa mostrou que havia diferença entre as entradas, mas a configuração ainda limitava a adaptação da rede.

## 4. Auditoria dos resultados antigos

**Motivo.** O aluno lembrava de resultados individuais melhores no projeto anterior. Conferimos os escores e o histórico do [repositório anterior](https://github.com/poledna0/ASVspoof-Spectrogram).

Recalcular os escores com o avaliador oficial reproduziu, por exemplo, 1,71% de EER da ResNet18 com CQT no eval antigo. O antigo treino usava 54.000 gravações e uma arquitetura e estratégia de ajuste diferentes. Os escores DEV podiam corresponder à última época, enquanto o checkpoint guardava a melhor. O ensemble publicado foi escolhido após comparar os dez candidatos no próprio eval, permitindo otimismo na estimativa do vencedor.

**Decisão.** Manter checkpoint, escores e métricas da mesma época. Definir o conjunto de modelos a avaliar usando desenvolvimento antes de consultar resultados de teste. O experimento novo registra os sete modelos previamente em um manifesto.

## 5. Segunda rodada com ajuste completo

**Concluída em 30/12/2026 às 00h29, conferida no servidor.** Testar se permitir mais adaptação da rede e ampliar o ajuste reduz o erro em desenvolvimento.

Liberamos todas as convoluções, mantivemos BatchNormalization congelada, ampliamos o ajuste para até 40 épocas, usamos taxa inicial de 0,00003 e redução pela metade após três épocas sem melhora. Dez épocas sem melhora encerram a fase.

**Resultado.** Todos os sete mapas melhoraram. CQT ficou em 1,87%, Log-Mel em 2,70% e multitaper em 2,78%. São resultados de desenvolvimento e uma semente. Os [valores completos e o CSV](11-resultados-piloto.md) permitem preparar a tabela do relatório.

**Interpretação.** O conjunto das mudanças ajudou. Alteramos múltiplos parâmetros, por isso atribuir o ganho a um deles exige ablações controladas.

## 6. Generalização em 2019

**Etapa atual, preparada em 30/12/2026.** Avaliar os sete checkpoints congelados nas condições vistas e inéditas do eval 2019.

**Por que agora.** Já escolhemos um checkpoint por mapa com base no desenvolvimento. Para responder à P1, precisamos medir se eles mantêm a qualidade quando a combinação acústica muda.

**Decisão prévia.** Avaliar os sete tipos, na mesma ordem, com os mesmos IDs e funções oficiais. Todos os resultados pertencem à tabela, incluindo mapas de desempenho inferior. O min t-DCF usa uma referência ASV eval comum. O limiar operacional de cada detector vem de seu desenvolvimento e é mantido no teste.

**Concluída em 30/12/2026 às 13h31, conferida diretamente no servidor.** O multitaper apresentou min t-DCF de 0,093259 nas condições vistas e 0,094671 nas inéditas. A CQT teve 0,094248 e 0,096087, respectivamente. Os 14 conjuntos de escores reproduziram as métricas registradas. A [tabela completa](13-generalizacao-2019.md#resultados) mostra os sete mapas e as limitações desta rodada.

**O que descobrir.** Se os melhores mapas em desenvolvimento continuam bem nas condições reservadas, quais condições concentram os erros e quanto o erro aumenta em pontos percentuais. A comparação de arquiteturas, sementes e diversidade de treino ainda faz parte da P1.

## Organização do código em 30/12/2026

Os módulos compartilhados foram agrupados em experimentos/comum, os testes em experimentos/testes e a implementação do treino em p1_treino_2019. Cada etapa tem sua configuração de exemplo e README. As entradas antigas encaminham para os mesmos componentes. Os caminhos relativos dos TXT seguem a pasta do arquivo, e o cache oficial permanece no local anterior. A [estrutura de código](../experimentos/README.md) documenta essas regras.

Essa reorganização foi feita no repositório de desenvolvimento. A avaliação iniciada no serra2 continua com o commit registrado em seu manifesto. Atualizar o checkout usado por uma fila exige esperar seu término, pois cada subprocesso importa os módulos disponíveis naquele checkout.

## 7. Experimentos posteriores

Os [protocolos de arquitetura e semente](../experimentos/p1_arquiteturas_2019/README.md) agora têm pastas individuais. A sequência planejada após a execução EfficientNet-B0 de semente 42 é ResNet50 de semente 42 e a repetição das duas arquiteturas com semente 43. Os sete mapas entram em todos os protocolos, com o mesmo orçamento e critério principal de min t-DCF.

**Fila confirmada em 30/12/2026 às 13h49.** A sessão `p1-protocolos-2019` no serra2 aguarda o término dos sete treinos EfficientNet-B0 da execução atual. Os 21 treinos adicionais usarão o commit `f7f7723` em uma cópia isolada, sem atualizar o checkout da execução ativa. Os 26 testes automatizados passaram também no servidor. Os caminhos de acompanhamento e as limitações estão no [registro da rodada](14-arquiteturas-e-selecao-dupla.md).

Em 30/12/2026, após a consulta do eval de 2019, foi preparada uma [rodada de arquiteturas e seleção dupla](14-arquiteturas-e-selecao-dupla.md). Ela usa EfficientNet-B0, os mesmos dados de treino e desenvolvimento e seleção principal por min t-DCF. O objetivo é investigar uma configuração melhor em desenvolvimento. Os resultados do teste de 2019 já são conhecidos, e essa motivação será declarada em análises posteriores. A rodada também guarda a melhor época por EER.

As próximas decisões seguem o [plano P1–P4](07-plano-experimental.md). Repetir sementes e grupos mede variabilidade. Comparar arquiteturas e quantidade/diversidade de condições completa os controles da P1. P2 combina especialistas da mesma arquitetura, P3 combina arquiteturas diferentes e P4 aprende a fusão com gating. O teste híbrido com waveform e Log-Mel continua como hipótese adicional aprovada.

O PA Real 2019 permanece registrado como acesso solicitado. O PA 2021 será avaliação externa das configurações fechadas. Em cada nova etapa, criar a pasta, registrar pergunta e protocolo antes da execução, e acrescentar os resultados conferidos depois.

## 8. Comparação controlada de canais

Em 30/12/2026, o usuário pediu comparar a mesma arquitetura com um canal cinza e três cópias do cinza. Foram definidos dois protocolos ResNet50, com semente 42 e sete mapas cada. Os pesos ImageNet são preservados, com soma dos kernels de entrada no braço de um canal e centralização comum nos dois. O [protocolo completo](../experimentos/p1_canais_2019/README.md) explica a adaptação, as diferenças em relação às rodadas anteriores e as limitações. A verificação local reproduziu o modelo salvo e encontrou diferença máxima inicial de 0,000001192 entre as saídas dos dois braços. Naquela consulta, os resultados de classificação ainda estavam pendentes.

**Fila de canais confirmada às 14h29 de 30/12.** A programação inicial aguardava o término dos protocolos anteriores. Os 14 treinos usam cópia isolada em 2f3b7a5. Os 27 testes e a verificação de equivalência passaram também no serra2. O [registro da etapa](../experimentos/p1_canais_2019/README.md) contém os critérios e as limitações. O agendamento operacional foi ajustado posteriormente no servidor.

## 9. Conferência parcial e retomada em 31/12/2026

**Conferido às 11h49.** Foram concluídos 19 dos 42 treinos: sete EfficientNet-B0 de semente 42, sete ResNet50 de semente 42, dois EfficientNet-B0 de semente 43 e três ResNet50 de um canal. As métricas oficiais foram reproduzidas dos escores dos 38 checkpoints dos dois critérios desses modelos.

A ResNet50 teve menor min t-DCF em cinco dos sete mapas na semente 42. A comparação completa de canais e a segunda semente ainda faltam. O [capítulo 15](15-resultados-parciais-2019.md) e seu CSV registram os números e as conclusões provisórias, sem substituir a avaliação anterior de generalização.

A fila de canais havia parado em 30/12, na leitura concorrente de um arquivo durante o LPC. Os três modelos completos foram preservados, a tentativa incompleta foi arquivada e os mapas restantes foram retomados em 31/12 às 11h44 com leitura NPY serializada. A conferência de 500 arquivos em oito threads reproduziu a leitura serial. Os ajustes operacionais temporários ficam no servidor. A situação final e a comparação completa serão acrescentadas após a conclusão e a conferência dos demais treinos.

## 10. Análise de complementaridade preparada em paralelo

Em 31/12/2026, enquanto os modelos restantes treinavam, foi preparado o módulo [p1_complementaridade_2019](../experimentos/p1_complementaridade_2019/README.md). Ele analisa escores de desenvolvimento de modelos já concluídos, em CPU, para identificar erros comuns e exclusivos por par e por classe. O [capítulo 16](16-complementaridade-dos-erros.md) explica o motivo, o tratamento dos limiares e as limitações.

Essa análise adianta a investigação de diversidade para P2/P3. Os modelos atuais pertencem ao mesmo grupo acústico, portanto ainda não representam especialistas treinados em salas distintas. O limite ideal calculado com os rótulos não será apresentado como resultado de ensemble. A primeira execução confirmada está registrada a seguir.

**Primeira execução conferida em 31/12 às 12h09.** Os 14 modelos completos da semente 42 foram analisados em CPU sobre os mesmos 19.800 áudios dev, gerando os 91 pares. Os 31 testes passaram também no servidor. Os checkouts de treino permaneceram intactos. No limiar dev de menor custo, a ResNet50+CQT teve 449 erros e a ResNet50+multitaper acertou 276 deles; os dois erraram juntos 173. Isso indica erros complementares nesse desenvolvimento, sem estimar desempenho de uma fusão. As [tabelas completas e a interpretação](16-complementaridade-dos-erros.md#primeira-execução-confirmada-em-31122026) registram também os erros exclusivos que uma fusão pode introduzir.

## 11. Revisão da documentação e reconstrução das contagens

Em 31/12/2026, o usuário pediu explicações que permitissem entender como cada número foi obtido e uma revisão geral do repositório. O [capítulo 17](17-como-reproduzir-cada-numero.md) passou a descrever o percurso FLAC, NPZ, catálogo, checkpoint, escore, limiar e decisão por ID, com exemplo fictício e a tabela real de quatro categorias do par CQT/multitaper.

Foi criado o comando explicar_par para reconstruir as decisões dos escores originais e exportar todos os IDs por categoria, verificando manifesto, métricas, limiares e contagens. A bateria passou a ter 32 testes. Foi acrescentado um verificador dos links locais e das contas das tabelas públicas; corrigimos descrições desatualizadas, acentos danificados e a indicação da etapa atual na página inicial. O escopo e os trabalhos pendentes estão no capítulo 17. Os códigos que alimentam os treinos não foram atualizados durante a revisão.

A reconstrução real do par CQT/multitaper em CPU, com commit 19538d0, reproduziu os 19.800 casos e as contagens divulgadas. Os 32 testes então existentes passaram no servidor. A revisão identificou também uma convenção diferente de igualdade ao limiar nos indicadores operacionais de generalização. A regra das próximas execuções foi padronizada e recebeu um teste adicional, totalizando 33 testes locais aprovados. As métricas oficiais e as tabelas históricas foram preservadas, com nota para comparar as contagens sob a mesma convenção.

## 12. Preparação multiview enquanto os treinos individuais continuam

Este item registra quando o código foi preparado. Sua execução científica ficou posicionada mais adiante no [cronograma de dependências](07-plano-experimental.md#ordem-de-execução-e-preparação-adiantada), depois do MoE de referência com especialistas individuais. A data da preparação não determina a prioridade experimental.

Em 31/12/2026, após discutir ensembles dentro de experts e fusão por atenção, o usuário pediu adiantar o código das próximas etapas. Foi criada a pasta [p1_multiview_2019](../experimentos/p1_multiview_2019/README.md), com carregador de vistas pareadas, concatenação, cross-attention bidirecional e teste CPU. O [capítulo 18](18-multiview-cqt-multitaper.md) registra a hipótese, os controles e o que falta integrar antes do experimento completo.

Essa preparação não acrescenta modelos à fila nem modifica os treinos individuais. O teste sintético exercita as duas entradas e a serialização, sem calcular métricas de desempenho. A integração com o treinador científico e o teste real de memória seguem pendentes. Uma eventual melhora com multiview será uma pergunta separada da futura fusão adaptativa de especialistas acústicos no MoE.

### Prioridade esclarecida após a preparação

O usuário definiu que primeiro precisamos do MoE com especialistas individuais para servir de comparação. A sequência passou a ficar explícita no plano: completar P1, executar P2 e P3, estabelecer P4 de referência e, depois, investigar os modelos multiview e o MoE com experts multiview. O código CQT+multitaper já feito permanece disponível, mas não conta como experimento de detecção concluído nem como MoE pronto. Não houve alteração nas filas por essa atualização documental.

## 13. Plano de estudos para a formação de base

Em 31/12/2026, o usuário informou o título “MODELAGEM DE REPRESENTAÇÕES LATENTES PARA DETECÇÃO DE ATAQUES DE AUDIO SPOOFING” e pediu uma sequência de estudos para compreender o trabalho. O [capítulo 19](19-plano-de-estudos.md) organiza a orientação inicial e as etapas de programação, matemática, áudio, protocolos, representações, redes, espaço latente, treinamento, métricas, método experimental, ensembles, atenção, MoE e comunicação científica.

Cada etapa tem objetivos, exercício, entrega ou critério de compreensão e referências. O roteiro distingue o título amplo do recorte PA atual e separa estudo de atenção/MoE da prioridade de execução dos experimentos. Essa atualização é educacional e não modifica os protocolos ou as filas.

## 14. Consulta em 01/01/2027 e interrupção do último bloco

Às 13h05, a consulta no servidor encontrou 38 treinos completos. Os cinco primeiros blocos terminaram; na ResNet50 de semente 43 faltam LPC, atraso de grupo, Log-Mel e CQT. O processo havia parado na checagem da GPU às 08h19, com incompatibilidade de biblioteca e módulo NVIDIA. Nenhum driver ou serviço foi alterado pela consulta.

As métricas oficiais dos 76 checkpoints dos modelos completos foram reproduzidas dos escores. O [capítulo 20](20-acompanhamento-2027-01-01.md) registra a tabela atual, os resultados dos dois braços de canais e os limites da interpretação. A continuação foi preparada no servidor para aguardar a recuperação da GPU, sem repetir modelos completos. Os detalhes operacionais temporários permanecem no armazenamento da execução.
