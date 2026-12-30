# P1 · Protocolos de arquiteturas e sementes

Cada pasta em protocolos representa um teste definido. O treinador é compartilhado entre ResNet50 e EfficientNet-B0 e conserva as duas opções de arquitetura. O código de criação das redes está em [treinar.py](../p1_treino_2019/treinar.py). O [protocolo científico](../../docs/14-arquiteturas-e-selecao-dupla.md) explica o motivo da rodada.

| Protocolo | Pergunta | Estado registrado em 30/12/2026 |
| --- | --- | --- |
| efficientnetb0_grupo0_semente42 | Como a EfficientNet-B0 se comporta com min t-DCF como critério principal? | Primeira execução em andamento no serra2 |
| resnet50_grupo0_semente42 | Como a ResNet50 se compara sob o mesmo critério e orçamento? | Próxima na fila |
| efficientnetb0_grupo0_semente43 | O resultado da EfficientNet muda com outra inicialização e embaralhamento? | Enfileirada depois da ResNet50 de semente 42 |
| resnet50_grupo0_semente43 | O resultado da ResNet50 muda com a mesma segunda semente? | Enfileirada por último |

Todos usam as mesmas gravações do grupo 0 e os sete mapas. A diferença entre os protocolos de semente 42 é somente a arquitetura. Na repetição da mesma arquitetura, muda somente a semente. O teto da GPU e os caminhos dos dados vêm de uma configuração de máquina separada.

## Executar um protocolo

Execute na raiz do projeto, com a configuração da máquina e uma saída nova.

~~~bash
python -m experimentos.p1_arquiteturas_2019.executar --protocolo experimentos/p1_arquiteturas_2019/protocolos/resnet50_grupo0_semente42/treino.txt --config preparacao_dados/saida/gpu.txt --saida experimentos/saida/p1_arquiteturas_2019/resnet50_grupo0_semente42/execucao_01
~~~

O executor copia o protocolo, resolve os caminhos de dados da configuração antes de salvar maquina.txt e registra as somas dos arquivos e o commit em manifesto.json. Antes do primeiro treino faz um teste rápido. Cada um dos sete mapas roda em um processo separado, com sua própria pasta, checkpoint, escores e log. A fila aguarda recursos da GPU entre modelos.

## Organização de uma saída

~~~text
resnet50_grupo0_semente42/execucao_01/
    protocolo.txt
    maquina.txt
    manifesto.json
    teste-rapido/
    teste-rapido.log
    stft/
    stft.log
    stft_alta/
    multitaper/
    lpc/
    group_delay/
    logmel/
    cqt/
    resumo_dev.csv
    concluido.json
~~~

Dentro de cada pasta de mapa, criterios/eer e criterios/min_tdcf preservam suas respectivas épocas. Os arquivos melhor.keras, melhor.json e escores_dev.csv na raiz de cada mapa correspondem ao critério principal registrado no protocolo.

O resumo_dev.csv é atualizado após cada modelo. A conclusão do protocolo exige os sete modelos. Uma falha interrompe a fila e mantém a saída para diagnóstico. Para repetir um protocolo incompleto, preserve a execução anterior e use outra pasta de saída.

## Execução inicial e sequência no servidor

A primeira execução EfficientNet-B0 de semente 42 foi iniciada antes de criar este executor, em ~/p1-arquiteturas-2019-3012/. Seus parâmetros correspondem ao protocolo registrado aqui e o commit original é 02b3260. A fila seguinte espera o marcador de conclusão dessa execução.

Os três testes adicionais usam uma cópia de código isolada e fixada em um commit. Assim, o checkout que fornece código ao treino atual continua na sua versão até terminar. Cada teste adicional terá uma pasta de saída própria em ~/p1-protocolos-2019-3012/resultados/.

As tabelas desta etapa usam desenvolvimento. Os resultados de eval 2019 já foram consultados antes de planejar esta rodada. Uma avaliação posterior nesse mesmo teste terá essa condição declarada. O PA 2021 permanece reservado. As diferenças observadas com duas sementes são descritivas e ainda têm incerteza elevada.
