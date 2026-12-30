# P1 · Treino e seleção em desenvolvimento

Esta etapa escolhe checkpoints usando treino e desenvolvimento de 2019. Cada mapa tem seu próprio modelo, com os mesmos IDs de gravação. O resultado registrado é o checkpoint com menor EER de desenvolvimento.

Execute a partir da raiz do projeto com `python -m experimentos.p1_treino_2019`, seguido das opções do [guia de treino](../../docs/10-treino-p1.md). A implementação compartilhada está em `experimentos/treinar_p1.py`.

- [Protocolo e comandos](../../docs/10-treino-p1.md).
- [Resultados das duas rodadas](../../docs/11-resultados-piloto.md).
- [Próxima etapa de generalização](../p1_generalizacao_2019/README.md).

Cada execução usa uma pasta nova, com config.json, historico.csv, melhor.keras, melhor.json e escores_dev.csv. As duas rodadas concluídas no serra2 permanecem registradas em `~/piloto-p1-837c536/treino-<tipo>` e `completo-<tipo>`.
