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

**Estado.** Código e protocolo preparados, com 19 testes passando no ambiente local e no servidor. A fila foi instalada no serra2 em 30/12/2026, com manifesto de sete checkpoints. A inferência tem teto de 8 GiB para compartilhar a placa. Os [resultados desta etapa](13-generalizacao-2019.md#resultados) serão preenchidos após executar e conferir a avaliação. O teste de software com matrizes sintéticas verifica a implementação.

**O que descobrir.** Se os melhores mapas em desenvolvimento continuam bem nas condições reservadas, quais condições concentram os erros e quanto o erro aumenta em pontos percentuais. A comparação de arquiteturas, sementes e diversidade de treino ainda faz parte da P1.

## Organização do código em 30/12/2026

Os módulos compartilhados foram agrupados em experimentos/comum, os testes em experimentos/testes e a implementação do treino em p1_treino_2019. Cada etapa tem sua configuração de exemplo e README. As entradas antigas encaminham para os mesmos componentes. Os caminhos relativos dos TXT seguem a pasta do arquivo, e o cache oficial permanece no local anterior. A [estrutura de código](../experimentos/README.md) documenta essas regras.

Essa reorganização foi feita no repositório de desenvolvimento. A avaliação iniciada no serra2 continua com o commit registrado em seu manifesto. Atualizar o checkout usado por uma fila exige esperar seu término, pois cada subprocesso importa os módulos disponíveis naquele checkout.

## 7. Experimentos posteriores

As próximas decisões seguem o [plano P1–P4](07-plano-experimental.md). Repetir sementes e grupos mede variabilidade. Comparar arquiteturas e quantidade/diversidade de condições completa os controles da P1. P2 combina especialistas da mesma arquitetura, P3 combina arquiteturas diferentes e P4 aprende a fusão com gating. O teste híbrido com waveform e Log-Mel continua como hipótese adicional aprovada.

O PA Real 2019 permanece registrado como acesso solicitado. O PA 2021 será avaliação externa das configurações fechadas. Em cada nova etapa, criar a pasta, registrar pergunta e protocolo antes da execução, e acrescentar os resultados conferidos depois.
