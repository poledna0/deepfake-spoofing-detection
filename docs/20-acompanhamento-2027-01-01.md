# 20 · Acompanhamento dos treinos em 01/01/2027

[Índice](README.md) · [Registro parcial anterior](15-resultados-parciais-2019.md) · [Cronograma](07-plano-experimental.md)

## Estado conferido no servidor

Na consulta iniciada às 13h05 de 01/01/2027, foram encontrados **38 dos 42 treinos completos**. A contagem exige registro final do processo e artefatos de resultado. Não inclui os testes rápidos de funcionamento.

| Experimento | Treinos completos | Estado |
| --- | --- | --- |
| EfficientNet-B0, semente 42 | 7 de 7 | Concluído |
| ResNet50, semente 42 | 7 de 7 | Concluído |
| EfficientNet-B0, semente 43 | 7 de 7 | Concluído |
| ResNet50 com um canal, semente 42 | 7 de 7 | Concluído |
| ResNet50 com três canais, semente 42 | 7 de 7 | Concluído |
| ResNet50, semente 43 | 3 de 7 | STFT, STFT alta e multitaper concluídos |

Faltam LPC, atraso de grupo, Log-Mel e CQT da ResNet50 com semente 43. A fila foi interrompida às 08h19, durante a conferência da disponibilidade da GPU, antes de iniciar o próximo mapa. O servidor passou a apresentar incompatibilidade entre a biblioteca NVIDIA instalada e o módulo carregado. A consulta não encontrou processos de treino da nossa conta ainda ativos.

Os pesos e escores concluídos foram preservados. A continuação foi preparada somente no servidor para aguardar uma consulta válida da GPU e recursos disponíveis, conservando os três modelos completos da última execução. Ela não instala drivers ou altera serviços. A regularização do ambiente depende da administração do servidor. Enquanto isso, não existe previsão confiável de conclusão em horário de calendário. Após a recuperação, os quatro treinos restantes devem exigir algumas horas, dependendo da parada antecipada e da carga compartilhada.

A espera roda em tmux e continua após fechar o terminal SSH. Ela não sobrevive a uma reinicialização do servidor. Se a manutenção exigir reinício, conferir novamente os arquivos concluídos e relançar a continuação depois, preservando qualquer tentativa incompleta.

**Conferência adicional às 13h11:** as consultas individuais das GPUs 0 e 1 retornaram o mesmo erro de inicialização da NVML. O problema observado envolve a biblioteca e o módulo NVIDIA compartilhados pelo servidor; mudar apenas o índice da placa não recuperou a consulta. A fila continua aguardando um ambiente em que seja possível conferir disponibilidade e uso dos dispositivos antes de iniciar.

## Conferência dos resultados

Reproduzimos EER e min t-DCF com as funções oficiais, a partir dos escores salvos dos dois critérios de cada treino completo: **76 checkpoints de 38 treinos**. Todos coincidiram com os resumos registrados. A [tabela parcial de 01/01](resultados/p1-grupo0-parcial-2027-01-01.csv) guarda os checkpoints principais, selecionados por min t-DCF dev, com EER da mesma época e commit de origem.

Os dados são de desenvolvimento do grupo 0. Esta consulta não avaliou novamente o eval de 2019 nem utilizou o PA 2021. O protocolo de cada braço está nos capítulos de [arquiteturas](14-arquiteturas-e-selecao-dupla.md) e [canais](../experimentos/p1_canais_2019/README.md).

## Comparação de canais agora completa para a semente 42

| Representação | Um canal: min t-DCF | Três canais: min t-DCF | Um canal: EER (%) | Três canais: EER (%) |
| --- | --- | --- | --- | --- |
| STFT | 0,093620 | 0,104581 | 3,4769 | 4,0231 |
| STFT alta | 0,299281 | 0,309943 | 12,0787 | 13,2222 |
| Multitaper | 0,065137 | 0,070131 | 2,5556 | 2,6111 |
| LPC | 0,094228 | 0,094572 | 3,8272 | 3,6605 |
| Atraso de grupo | 0,114015 | 0,113739 | 4,7778 | 4,7778 |
| Log-Mel | 0,071719 | 0,072840 | 2,6991 | 2,8889 |
| CQT | 0,043012 | 0,040879 | 1,9151 | 1,6960 |

O braço de um canal apresentou menor min t-DCF em cinco dos sete mapas; o de três canais foi melhor na CQT e por diferença pequena no atraso de grupo. Portanto, esta semente não sustenta uma regra universal de que um canal ou três canais seja melhor. O EER pode ordenar resultados de maneira diferente, como no LPC.

O menor min t-DCF entre os checkpoints principais dos 38 treinos conferidos pertence à CQT de três canais: **0,040879**, com **EER de 1,6960%**. Isso é um resultado no desenvolvimento, selecionado nesse mesmo conjunto. Os braços de canais usam centralização comum própria, diferente da ResNet50 convencional. Uma comparação com a rodada convencional envolve também essa mudança de pré-processamento.

Os modelos de canais partem de pesos RGB adaptados, não de um acervo pré-treinado originalmente em cinza. A soma dos kernels de entrada preserva a função inicial no braço de um canal; os dois braços têm parametrização e dinâmica de ajuste diferentes. Ainda são necessários controles adicionais para avaliar estabilidade e generalização.

## Próximas ações

### Conclusões provisórias e decisões que ainda faltam

A CQT segue como representação forte no desenvolvimento, e o melhor checkpoint principal desta consulta é o braço CQT de três canais. A comparação completa dos canais não indica superioridade universal: um canal venceu em cinco mapas pelo min t-DCF, mas perdeu na CQT. Os três canais continuam sendo cópias do mesmo cinza, portanto esse resultado não significa que criamos informação de cor.

A ResNet50 venceu a EfficientNet-B0 em cinco mapas da semente 42. A EfficientNet já tem as duas sementes completas, mas a comparação entre arquiteturas na semente 43 ainda aguarda os quatro mapas da ResNet. A estabilidade da arquitetura não deve ser concluída de uma repetição parcial.

A complementaridade CQT/multitaper foi medida nos modelos da análise do capítulo 16, com seus limiares dev. Isso não é um resultado de ensemble ou MoE, nem foi automaticamente refeito para o novo melhor modelo CQT de canais. Os resultados atuais usam desenvolvimento e não comprovam a transferência para ambientes reais ou para 2021.

### Sequência após a recuperação da GPU

Primeiro, aguardar a recuperação do ambiente da GPU e concluir os quatro mapas pendentes, preservando a execução original. Depois, reproduzir as métricas restantes e consolidar a comparação entre arquiteturas, canais e sementes. As tabelas datadas anteriores permanecem como histórico; não devem ser tratadas como a contagem atual.

Na P1, ainda precisamos fechar os controles de diversidade e quantidade de condições acústicas e avaliar a generalização das configurações congeladas. Os checkpoints novos ainda não receberam a mesma avaliação de 2019 feita com os modelos da rodada anterior. Qualquer nova consulta ao eval 2019 deve declarar que esse teste já foi observado; o PA 2021 permanece reservado. Com esses controles, poderemos preparar especialistas individuais e depois os ensembles homogêneos de P2, heterogêneos de P3 e o MoE de referência de P4.

O próximo experimento científico segue a prioridade do plano do orientador. Os componentes multiview continuam preparados para uma extensão posterior ao MoE de referência e não foram acrescentados à fila. Os ajustes operacionais temporários permanecem somente no servidor.
