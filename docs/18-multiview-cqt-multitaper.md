# 18 · Preparar CQT e multitaper como duas entradas

[Índice](README.md) · [Código e testes](../experimentos/p1_multiview_2019/README.md) · [Complementaridade observada](16-complementaridade-dos-erros.md)

**Posição no cronograma, definida em 31/12/2026:** o código e os testes CPU deste capítulo foram preparados antecipadamente. A execução científica da extensão fica para depois do MoE de referência com especialistas individuais de P3. Consulte a [ordem de execução](07-plano-experimental.md#ordem-de-execução-e-preparação-adiantada). O módulo não é um MoE implementado nem um ensemble interno já treinado.

## Pergunta e motivação

Queremos investigar se aprender a combinar características da CQT e do multitaper melhora o detector em relação a usar cada representação sozinha. A análise dos modelos individuais mostrou erros complementares no desenvolvimento. Isso motiva uma hipótese, sem garantir que uma rede conjunta consiga aproveitar essa diferença.

São duas representações do mesmo áudio, chamadas de vistas. Não estamos combinando dois áudios e não estamos enviando waveform nesta etapa. A proposta de áudio bruto com Log-Mel continua sendo outra hipótese, já registrada no plano. A preparação atual pertence à P1 como comparação de representação. Ainda não cria especialistas por condições acústicas de P3 nem um gate de P4.

## Duas fusões para comparar

```mermaid
flowchart LR
    A[CQT do ID X] --> B[ResNet50 do ramo CQT]
    C[Multitaper do ID X] --> D[ResNet50 do ramo multitaper]
    B --> E[Projeção das características]
    D --> F[Projeção das características]
    E --> G[Concatenação ou atenção entre vistas]
    F --> G
    G --> H[Cabeça de classificação]
    H --> I[Um logit de replay para o ID X]
```

Os ramos têm pesos independentes. O construtor padrão usa ResNet50 com pesos ImageNet, sem a cabeça original e sem pooling global no extrator. Cada mapa de entrada é uma matriz cinza repetida em três canais, float32 na escala 0–255, com pré-processamento ResNet em seu ramo. Os NPZs existentes podem ser usados sem regeneração.

Cada extrator produz um mapa de 7 × 7 × 2.048 para entrada 224 × 224. Transformamos as 49 posições em uma sequência de vetores e projetamos cada vetor para 64 números, seguida de LayerNormalization. Uma posição dessa sequência resume uma região da representação; não corresponde diretamente a uma amostra de áudio.

Na variante **concatenação**, fazemos a média dos 49 vetores em cada ramo e juntamos os dois vetores de 64 posições. A cabeça recebe 128 características, passa por Dense de 128 unidades com ReLU e Dropout de 0,3, e produz um logit. A rede aprende os parâmetros dessa combinação durante o treino.

Na variante **atenção**, aplicamos cross-attention nos dois sentidos antes das médias. Os vetores CQT são queries que consultam keys e values do multitaper; em paralelo, o multitaper consulta a CQT. Há quatro cabeças, com 16 dimensões por cabeça, dropout de 0,1, conexão residual e normalização. O restante da cabeça é igual ao da concatenação. Não é uma votação nem uma média das probabilidades dos modelos individuais.

Os mapas têm escalas de frequência diferentes. O código não pressupõe que a linha 100 da CQT signifique a mesma frequência da linha 100 do multitaper. A consulta por atenção alcança todas as posições da outra vista. Não incluímos codificação posicional explícita nos tokens; a localização é representada apenas indiretamente pelas características convolucionais. A arquitetura não garante alinhamento físico de eventos, interpretabilidade dos pesos ou melhora na detecção.

## Pareamento, rótulos e vazamento

O dataset é construído de registros únicos, contendo ID, os dois caminhos e uma única classe. Um registro gera um dicionário de entradas cqt/multitaper e um rótulo. Quando há embaralhamento, o registro inteiro se move. Não existem dois datasets independentes que possam perder a correspondência entre áudios.

O carregador rejeita IDs duplicados, mistura de treino com dev no mesmo dataset, IDs de eval, classes fora de 0/1, caminhos que saem da raiz e nomes de arquivo que não correspondem ao ID. O leitor NPZ confere chave da vista, tipo uint8, dimensão 224 × 224 e integridade do arquivo. As verificações de locutores, condições acústicas e hashes continuam sendo responsabilidade da preparação comum da rodada e devem ser chamadas pelo futuro treinador.

O teste de funcionamento usa matrizes artificiais de valores conhecidos para verificar os dois ramos e o rótulo por ID. Isso confere o encadeamento, não a qualidade das representações. A comparação científica usará os mesmos IDs de treino e dev das referências e deixará o PA 2021 reservado. O eval 2019 já foi consultado anteriormente; qualquer novo uso desse teste precisa declarar essa condição.

## O que foi implementado e o que falta

Estão preparados o carregador pareado, as duas arquiteturas, a função que libera as convoluções dos dois ramos mantendo BatchNormalization congelada e o teste CPU. As bases são chamadas com training=False, mantendo o comportamento de inferência da normalização durante o ajuste; as convoluções liberadas ainda recebem gradientes. Para alterar os pesos treináveis, é necessário recompilar o modelo, como faz o verificador.

O teste faz uma atualização na cabeça e outra após liberar as bases. Confere perda finita, gradientes não nulos em relação às duas entradas, congelamento das normalizações e igualdade das predições após salvar e recarregar. Usa pesos aleatórios para dispensar download; não estima desempenho com ImageNet, nem EER ou min t-DCF. O teste rápido padrão usa uma rede pequena; a opção --extrator resnet50 exercita as duas bases reais. Os modelos salvos no teste são apenas artefatos de validação estrutural.

Ainda falta integrar os componentes ao treinador de experimento, com as métricas oficiais, seleção principal por min t-DCF, dois checkpoints, escores da mesma época, hashes e manifesto. Não iniciamos nem enfileiramos o experimento completo ao preparar esses módulos. Também não foi implementado carregar os checkpoints individuais CQT/multitaper como inicialização dos ramos. Usar ImageNet ou os checkpoints do projeto precisa ser uma escolha explícita do protocolo.

### Verificação confirmada em 31/12/2026

As duas variantes passaram localmente pelo teste CPU com o extrator pequeno e também com duas ResNet50 reais de pesos aleatórios. Foram conferidos os pares de entrada, perdas finitas, bases inalteradas na fase da cabeça, atualização de pesos nas duas bases após liberar o ajuste, gradientes nas duas entradas, BatchNormalization congelada e reprodução das predições após recarregar. A variante de concatenação possui 47.454.593 parâmetros e a de atenção 47.488.129, incluindo os parâmetros não treináveis. Esses números não são uma medida de desempenho de detecção.

O teste com ResNet50 usou TensorFlow 2.21.0, Keras 3.16.0 e NumPy 2.5.5. A bateria de 35 testes automatizados passou localmente; o verificador de documentação conferiu 33 documentos e a consistência das tabelas públicas. O teste CPU registra configuração, versões e hashes dos módulos em concluido.json. Um hash de commit isolado não basta para identificar mudanças de desenvolvimento ainda não commitadas; os hashes de fonte permitem conferir quais arquivos um teste novo usou.

## Controles necessários antes de treinar

| Comparação | Controle necessário |
| --- | --- |
| CQT individual versus multitaper individual | Mesmos IDs, grupo, sementes, métricas e orçamento |
| Individual versus duas entradas | Declarar que o modelo conjunto tem dois extratores e maior custo |
| Concatenação versus atenção | Mesmo pareamento, extratores, projeções, cabeça, inicialização e regra de seleção |
| Efeito da atenção | Registrar parâmetros e custo adicionais; definir um controle de capacidade para uma atribuição mais forte |
| Uma semente versus outra | Repetir o protocolo sem escolher apenas a semente favorável |

O custo da atenção é sobre 49 tokens por ramo, mas os dois extratores podem aumentar bastante a memória de treinamento. Não presumir que o lote 32 dos modelos individuais cabe no mesmo teto. O primeiro teste real deve medir pico de memória, duração e leitura nas duas fases, começando com lote menor. Qualquer mudança de lote precisa ser documentada e considerada nos controles.

Depois desse teste podemos fechar o orçamento e realizar a comparação no desenvolvimento. O resultado da atenção precisa superar um controle simples para justificar a complexidade. Uma fusão convencional de escores é outro controle possível, desde que as escalas sejam tratadas e a avaliação seja definida antes de consultar o teste.

## Relação com MoE e próximos passos

Um expert futuro pode ser um modelo multiview completo. O gate do MoE combinaria as respostas de especialistas treinados em subconjuntos acústicos diferentes. Os modelos atuais do grupo 0 ainda não fornecem essa especialização. Ganho do multiview e ganho do gate são perguntas diferentes e precisam de controles separados.

Enquanto as filas existentes terminam, o código e os testes CPU ficam preservados como preparação antecipada. A prioridade experimental é completar os controles da P1, desenvolver P2/P3 e estabelecer o MoE de referência da P4 com especialistas individuais. O módulo multiview não será acrescentado à fila por estar disponível.

Após estabelecer essa referência, retomaremos a extensão com integração ao treinador, teste real de memória, comparação de concatenação com atenção e avaliação das configurações fechadas. Somente depois poderemos substituir os experts individuais por experts multiview e comparar os dois MoEs. Essa ordem permite investigar separadamente o efeito da fusão das representações e o efeito da fusão adaptativa entre especialistas. A combinação de custos e capacidades diferentes continua exigindo controles; a ordem de execução, por si só, não elimina esses fatores.
