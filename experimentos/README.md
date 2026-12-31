# Experimentos do ASVspoof PA

O [diário dos experimentos](../docs/12-linha-do-tempo.md) registra a ordem de execução, os motivos de cada etapa e os resultados observados. O [plano do orientador](../docs/07-plano-experimental.md) define P1 a P4.

| Pasta | Pergunta | Entrada | Resultado |
| --- | --- | --- | --- |
| [p1_treino_2019](p1_treino_2019/README.md) | Qual representação e configuração aprende melhor no desenvolvimento? | Treino e dev de 2019 | Checkpoint e escores de desenvolvimento de cada um dos sete mapas |
| [p1_generalizacao_2019](p1_generalizacao_2019/README.md) | Quanto o erro aumenta em combinações acústicas inéditas? | Checkpoints congelados e eval de 2019 | Tabela comum dos sete mapas, por condição vista e inédita |
| [p1_arquiteturas_2019](p1_arquiteturas_2019/README.md) | Qual arquitetura e semente produz resultados mais estáveis? | Protocolos individuais e os mesmos dados de treino/dev | Tabela dos sete mapas por arquitetura e semente |
| [p1_complementaridade_2019](p1_complementaridade_2019/README.md) | Quais modelos cometem erros diferentes? | Escores dev de checkpoints completos | Pares de modelos, erros por condição e decisões alinhadas por ID, em CPU |
| [p1_multiview_2019](p1_multiview_2019/README.md) | Como preparar a fusão aprendida de CQT e multitaper? | Duas vistas do mesmo ID | Código e teste CPU adiantados; extensão experimental reservada para depois do MoE de referência |

## Estrutura do código

| Pasta | Responsabilidade |
| --- | --- |
| comum/ | Métricas oficiais, interpretação da GPU, pausas, raízes de caminhos e leitura dos catálogos P1 |
| p1_treino_2019/ | Treinador, configuração de exemplo e teste sintético das duas fases |
| p1_generalizacao_2019/ | Manifesto, inferência congelada e consolidação da avaliação |
| testes/ | Testes automatizados de métricas, dados, GPU, caminhos e generalização |
| saida/ | Cache do avaliador e resultados locais, ignorados pelo Git |

Os arquivos pequenos treinar_p1.py, testar_fluxo.py, avaliador_2019.py, metricas.py e dados_p1.py na raiz encaminham os imports e comandos antigos para a implementação organizada. Isso permite reproduzir comandos registrados nos primeiros experimentos. As implementações vivem nas pastas acima.

Treino e avaliação compartilham comum/recursos.py para interpretar índice da GPU, memória, tempo ativo e pausa mínima. A avaliação lê diretamente esses componentes comuns. Os arquivos de configuração de exemplo ficam junto da etapa que os utiliza.

## Regras dos caminhos

Caminhos de dados relativos dentro de um TXT são resolvidos em relação à pasta desse TXT. Isso inclui espectrogramas, saida, asv_dev, asv_eval e cada entrada em modelos. O símbolo ~ representa o home da conta que executa Python. Um caminho absoluto continua absoluto.

O caminho de --config e o de --saida fornecidos no comando são resolvidos a partir do diretório do terminal, com expansão de ~. Use caminhos absolutos nos scripts tmux. Os caminhos padrão do treinador e o cache oficial usam a raiz física do projeto, calculada em comum/caminhos.py. O cache continua em experimentos/saida/tdcf2019.zip.

Copie p1_treino_2019/config.exemplo.txt para preparacao_dados/saida/gpu.txt antes de ajustar os caminhos. O exemplo tem caminhos relativos pensados para essa cópia. Para generalização, o exemplo usa caminhos absolutos do serra2, que precisam ser ajustados em outra máquina.

## Conferências

Execute na raiz do projeto.

~~~bash
python -m unittest discover -s experimentos -v
python -m experimentos.verificar_documentacao
python -m experimentos.p1_treino_2019 --help
python -m experimentos.p1_generalizacao_2019.avaliar --help
python -m experimentos.p1_treino_2019.testar_fluxo --ajuste completo
~~~

O teste sintético precisa dos catálogos locais de treino e dev, mas gera matrizes temporárias. Ele verifica as duas fases, o salvamento e a reprodução dos escores. Os testes de caminhos cobrem o cache, as opções da GPU, o diretório de execução e a compatibilidade dos imports antigos.

O verificador de documentação confere destinos de links locais e a consistência das contagens nas tabelas públicas de complementaridade. Ele não consulta sites externos nem valida âncoras internas. O [guia de reprodução dos números](../docs/17-como-reproduzir-cada-numero.md) explica como reconstruir também as decisões por gravação.

## Organização das execuções novas

Use uma pasta nova para cada experimento, grupo e execução, por exemplo `experimentos/saida/p1_generalizacao_2019/grupo_0/execucao_01/`. A raiz de saída é ignorada pelo Git. Os scripts de uma etapa ficam em sua pasta própria, e o resultado fica sob saida.

O Git guarda o protocolo, as decisões e tabelas agregadas em docs/resultados. Os NPZs, checkpoints e escores por gravação ficam no armazenamento do experimento. O manifesto da avaliação registra hashes dos checkpoints, catálogos e escores dev para conferir exatamente quais arquivos foram usados.

Os próximos experimentos de quantidade/diversidade de condições, arquiteturas e sementes entram na P1. P2, P3 e P4 terão pastas e protocolos próprios quando forem implementados. O PA 2021 fica reservado à avaliação externa após as escolhas experimentais.

## Comparação de canais

A pasta [p1_canais_2019](p1_canais_2019/README.md) reúne os protocolos de um e três canais da ResNet50. Ambos reutilizam o executor de protocolos e guardam saídas próprias. O verificador CPU pode ser executado com `python -m experimentos.p1_canais_2019.verificar`. O [registro parcial de 31/12](../docs/15-resultados-parciais-2019.md) documenta os resultados conferidos e os controles pendentes.
