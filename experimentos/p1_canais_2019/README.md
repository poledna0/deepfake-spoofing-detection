# P1 · Um canal e três canais com o mesmo espectrograma

## Pergunta e motivo

O espectrograma é uma matriz cinza. Copiá-la para três canais permite usar uma rede RGB, mas não acrescenta informação. Esta etapa compara uma ResNet50 com entrada de um canal e outra com três cópias do mesmo cinza, preservando a maior parte dos pesos ImageNet em ambas. A hipótese é que a parametrização da primeira convolução possa alterar o ajuste. Não há promessa de melhora.

## Controle dos pesos e da escala

Os dois braços usam a mesma ResNet50 pré-treinada. No braço de um canal, o kernel da primeira convolução é a **soma**, nos canais de entrada, do kernel RGB original. Os demais pesos e vieses são copiados. Para uma entrada repetida nos três canais, essa soma preserva matematicamente a primeira convolução. As saídas iniciais podem apresentar pequenas diferenças numéricas de ponto flutuante.

Os dois braços subtraem a mesma constante, a média das três médias do pré-processamento ResNet. Esse controle permite a equivalência inicial. O pré-processamento RGB convencional subtrai uma média diferente por canal, portanto não serviria para esse teste sem outras correções. As rodadas anteriores conservam seu pré-processamento original. Comparar diretamente esta rodada com a anterior envolve também essa diferença de centralização.

A cabeça é inicializada com a mesma semente nos dois braços. Durante o ajuste completo, o braço de três canais possui três kernels treináveis de entrada e o de um canal possui um. Essa mudança na parametrização também muda a dinâmica dos gradientes. O teste mede o conjunto dessas consequências, sem demonstrar que um canal contém mais informação. O modelo de um canal foi **adaptado de pesos RGB** e não foi pré-treinado originalmente em um acervo cinza.

## Protocolo e saídas

Usar os sete mapas, grupo 0, semente 42, 36.000 gravações de treino e 19.800 de desenvolvimento. Treinar a cabeça por cinco épocas e ajustar todas as convoluções por até 40, com BatchNormalization congelada. Lote 32, taxa de ajuste 0,00003 e parada após dez épocas sem melhora do min t-DCF. Guardar separadamente o melhor checkpoint por EER e por min t-DCF. As funções oficiais continuam compartilhadas com os experimentos anteriores.

Cada braço tem seu TXT em protocolos/. Executar pelo mesmo executor de protocolos, com uma saída nova por braço. Cada mapa terá checkpoint, escores, histórico e log próprios. O resumo_dev.csv permite comparar min t-DCF e EER. Não usar eval 2019 ou 2021 para escolher parâmetros desta etapa. O eval 2019 já foi consultado em etapa anterior, fato registrado na linha do tempo.

~~~bash
python -m experimentos.p1_arquiteturas_2019.executar --protocolo experimentos/p1_canais_2019/protocolos/resnet50_cinza1_grupo0_semente42/treino.txt --config /caminho/config.txt --saida /caminho/resultados/resnet50_cinza1/execucao_01
~~~

Repetir com o TXT cinza3 e outra pasta. A sequência tem 14 treinos completos, além dos testes rápidos. Uma única semente produz uma comparação exploratória. Repetir sementes será necessário para avaliar estabilidade.

## Validação e execução

Antes de enfileirar, verificar a equivalência numérica das saídas iniciais em CPU, as dimensões dos dois braços, o carregamento dos canais e o recarregamento dos modelos salvos. O teste usa matrizes sintéticas e não mede desempenho na tarefa. A fila deve aguardar a conclusão dos protocolos anteriores, executar um modelo por processo e respeitar a configuração compartilhada da GPU. Resultados completos ainda pendentes.
