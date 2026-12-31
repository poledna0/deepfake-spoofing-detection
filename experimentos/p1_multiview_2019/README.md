# P1 · Preparação multiview CQT + multitaper

O [capítulo 18](../../docs/18-multiview-cqt-multitaper.md) explica a pergunta, as arquiteturas e o que falta antes do experimento completo. Esta pasta contém os componentes e testes de funcionamento. Não inicia treino na GPU nem muda as filas existentes.

**Prioridade:** preparação antecipada de uma extensão futura. Primeiro completar P1–P3 e obter o MoE de referência com especialistas individuais. Depois retomar os experimentos multiview e sua possível utilização dentro dos experts. A [ordem no plano experimental](../../docs/07-plano-experimental.md#ordem-de-execução-e-preparação-adiantada) distingue código preparado de experimento executado.

| Arquivo | Responsabilidade |
| --- | --- |
| dados.py | Validar IDs e carregar as duas vistas em um único dataset |
| modelos.py | Construir concatenação e cross-attention, com extratores ResNet50 independentes |
| verificar.py | Testar em CPU o pareamento, as duas fases, os gradientes e a serialização |

## Teste sem dados e sem baixar pesos

Execute na raiz do projeto, usando o ambiente TensorFlow já instalado.

```bash
python -m experimentos.p1_multiview_2019.verificar
python -m experimentos.p1_multiview_2019.verificar --extrator resnet50
```

O primeiro comando usa um extrator pequeno apenas para testar o encadeamento. O segundo usa duas ResNet50 reais, com pesos aleatórios e matrizes sintéticas. Ambos usam somente CPU. Eles não medem EER ou min t-DCF e não avaliam pré-treinamento. As saídas ficam em experimentos/saida/p1_multiview_2019/teste_cpu_.../; opcionalmente passe --saida com uma pasta nova.

O padrão do construtor científico é pesos ImageNet; o teste passa pesos=None para ser independente de download. Não execute o construtor antes de configurar a GPU em um futuro treinador. Cada modelo salvo possui entradas nomeadas cqt e multitaper e uma saída logit_spoof. O teste não usa os pesos dos modelos individuais já treinados; esse reaproveitamento ainda não foi implementado.

## Integração futura com os dados reais

Use ler_rodada do módulo comum com tipos=("cqt", "multitaper") para obter os registros e conferir os catálogos do grupo. Passe dados["train"] e dados["dev"] separadamente para dataset_pareado. A função exige IDs de uma única partição por dataset, classe válida, caminhos relativos da vista correta e nomes de arquivo iguais ao ID. Carrega primeiro as duas matrizes do mesmo registro e só então entrega o par com um rótulo.

O embaralhamento atua nos registros inteiros. A leitura NPY usa um trabalhador, por causa do erro de parsing concorrente observado no servidor; o prefetch é de um lote. Isso prioriza integridade e uso previsível de memória. Antes de um treino completo, medir o desempenho de leitura e o pico de memória nas duas fases com dados reais.

Os componentes ainda precisam ser ligados a um treinador multiview com seleção por min t-DCF, checkpoint adicional por EER, hashes, escores por ID e manifesto. Os protocolos finais, os controles de orçamento e a avaliação reservada precisam ser fechados antes de executar a comparação científica. Os treinadores individuais permanecem disponíveis.
