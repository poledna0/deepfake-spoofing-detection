# Experimentos do ASVspoof PA

O [diário dos experimentos](../docs/12-linha-do-tempo.md) registra a ordem de execução, os motivos de cada etapa e os resultados observados. O [plano do orientador](../docs/07-plano-experimental.md) define P1 a P4.

| Pasta | Pergunta | Entrada | Resultado |
| --- | --- | --- | --- |
| [p1_treino_2019](p1_treino_2019/README.md) | Qual representação e configuração aprende melhor no desenvolvimento? | Treino e dev de 2019 | Checkpoint e escores de desenvolvimento de cada um dos sete mapas |
| [p1_generalizacao_2019](p1_generalizacao_2019/README.md) | Quanto o erro aumenta em combinações acústicas inéditas? | Checkpoints congelados e eval de 2019 | Tabela comum dos sete mapas, por condição vista e inédita |

Os módulos na raiz de experimentos fornecem treino, leitura de dados, métricas, controle da GPU e testes compartilhados. As entradas existentes continuam disponíveis para reproduzir execuções anteriores.

## Organização das execuções novas

Use uma pasta nova para cada experimento, grupo e execução, por exemplo `experimentos/saida/p1_generalizacao_2019/grupo_0/execucao_01/`. A raiz de saída é ignorada pelo Git. Os scripts de uma etapa ficam em sua pasta própria, e o resultado fica sob saida.

O Git guarda o protocolo, as decisões e tabelas agregadas em docs/resultados. Os NPZs, checkpoints e escores por gravação ficam no armazenamento do experimento. O manifesto da avaliação registra hashes dos checkpoints, catálogos e escores dev para conferir exatamente quais arquivos foram usados.

Os próximos experimentos de quantidade/diversidade de condições, arquiteturas e sementes entram na P1. P2, P3 e P4 terão pastas e protocolos próprios quando forem implementados. O PA 2021 fica reservado à avaliação externa após as escolhas experimentais.
