# resnet50, grupo 0, semente 42

Testar a ResNet50 com seleção por min t-DCF, preservando o orçamento da EfficientNet-B0. Isso permite comparar as duas arquiteturas sob o mesmo critério.

A configuração completa está em treino.txt. Os mesmos 36.000 áudios de treino e 19.800 de desenvolvimento do grupo 0 são usados. Cada um dos sete mapas recebe um modelo independente. Os checkpoints por EER e min t-DCF são preservados. A tabela final vem dos escores de desenvolvimento.

Estado de planejamento em 30/12/2026. Este protocolo entra na fila após a conclusão dos anteriores. Os resultados devem ser registrados após conferência no servidor.
