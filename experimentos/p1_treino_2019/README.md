# P1 · Treino e seleção em desenvolvimento

Esta etapa escolhe checkpoints usando treino e desenvolvimento de 2019. Cada mapa tem seu próprio modelo, com os mesmos IDs de gravação. A opção --criterio define a seleção principal entre eer e min_tdcf. Os dois melhores checkpoints ficam preservados em criterios/. As opções de arquitetura são resnet50 e efficientnetb0.

Execute a partir da raiz do projeto com `python -m experimentos.p1_treino_2019`, seguido das opções do [guia de treino](../../docs/10-treino-p1.md). A implementação está em treinar.py, e a configuração de exemplo fica em config.exemplo.txt.

- [Protocolo e comandos](../../docs/10-treino-p1.md).
- [Resultados das duas rodadas](../../docs/11-resultados-piloto.md).
- [Próxima etapa de generalização](../p1_generalizacao_2019/README.md).
- [Nova rodada de arquiteturas e seleção dupla](../../docs/14-arquiteturas-e-selecao-dupla.md).

Cada execução usa uma pasta nova, com config.json, historico.csv, melhor.keras, melhor.json e escores_dev.csv. As duas rodadas concluídas no serra2 permanecem registradas em `~/piloto-p1-837c536/treino-<tipo>` e `completo-<tipo>`.
