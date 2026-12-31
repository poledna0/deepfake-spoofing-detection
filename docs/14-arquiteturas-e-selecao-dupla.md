# P1 · Arquiteturas e seleção pelos dois critérios

[Índice](README.md) · [Linha do tempo](12-linha-do-tempo.md) · [Treinador](../experimentos/p1_treino_2019/treinar.py)

## Motivo e pergunta

A ResNet50 melhorou com ajuste completo, mas a avaliação de 2019 mostrou erro maior que no desenvolvimento. A nova rodada investiga se outra arquitetura pré-treinada reduz o custo em desenvolvimento e se o checkpoint escolhido por min t-DCF difere daquele escolhido por EER.

Os resultados de eval 2019 já foram consultados. A motivação desta rodada foi influenciada por eles. Ajustes novos usam apenas treino e desenvolvimento. Uma eventual nova avaliação no mesmo eval deverá ser descrita como análise posterior à consulta desse teste. O PA 2021 continua reservado para a avaliação externa após fechar as decisões.

## Protocolo definido antes da execução

Usar EfficientNet-B0 com pesos ImageNet nos sete mapas, mantendo o grupo 0, os mesmos 36.000 IDs de treino, os 19.800 de desenvolvimento e a semente 42. A rede recebe três cópias da matriz de 224 × 224, em valores de 0 a 255. O pré-processamento da EfficientNet já está no modelo. A ResNet50 mantém seu pré-processamento próprio. [Documentação da EfficientNet](https://keras.io/api/applications/efficientnet/)

Treinar a cabeça por até cinco épocas com taxa 0,001 e ajustar todas as convoluções por até 40 épocas com taxa inicial 0,00003. BatchNormalization continua congelada. Usar min t-DCF do desenvolvimento para selecionar o modelo principal, reduzir a taxa após três épocas sem melhora e parar após dez. Manter os pesos das classes da rodada anterior.

Como a arquitetura e o critério principal mudaram juntos, a comparação com as rodadas anteriores mede essa configuração inteira. Os dois checkpoints de cada nova execução ajudam a analisar o efeito do critério dentro da mesma trajetória de treino. A comparação estritamente controlada entre arquiteturas exige também executar a ResNet50 com esse novo critério e o mesmo orçamento.

## Dois checkpoints por modelo

O programa calcula EER e min t-DCF a cada época com as funções oficiais e mantém:

| Pasta ou arquivo | Conteúdo |
| --- | --- |
| criterios/eer/ | Modelo, resumo e escores da época de menor EER dev |
| criterios/min_tdcf/ | Modelo, resumo e escores da época de menor min t-DCF dev |
| melhor.keras e melhor.json na raiz | Checkpoint do critério indicado por --criterio |
| escores_dev.csv na raiz | Escores da mesma época do checkpoint principal |
| config.json | Arquitetura, critério, dados, taxas e hashes |

Cada checkpoint guarda suas próprias métricas e escores. Se os dois critérios escolherem a mesma época, os dois registros permanecem. O histórico permite verificar a seleção. A opção padrão continua sendo eer para reproduzir os comandos antigos. A nova rodada passa explicitamente --criterio min_tdcf.

## Comando de referência

Execute na raiz do projeto, com uma configuração local válida e uma pasta nova.

~~~bash
python -m experimentos.p1_treino_2019 --config preparacao_dados/saida/gpu.txt --tipos cqt --grupo 0 --semente 42 --lote 32 --exigir-gpu --arquitetura efficientnetb0 --ajuste completo --taxa-ajuste 0.00003 --epocas-ajuste 40 --paciencia 10 --criterio min_tdcf --saida experimentos/saida/p1_arquiteturas_2019/grupo_0/efficientnetb0_cqt
~~~

Para os sete tipos, usar --tipos todos. O executor mantém um processo por mapa. No servidor, a fila deve conferir a disponibilidade da placa antes de cada processo e realizar um teste rápido com lote 32 antes do treino completo.

O teto de memória e a pausa vêm da seção gpu do TXT. A nova rodada usa teto de 8 GiB e tempo ativo alvo de 70% para compartilhar a placa.

## Validação e resultados

### Protocolos separados e próximos controles

Cada teste tem sua própria pasta em [protocolos](../experimentos/p1_arquiteturas_2019/README.md), com README e treino.txt. A ResNet50 permanece disponível no treinador compartilhado, assim como a EfficientNet-B0. As execuções usam pastas de saída independentes e registram o commit. Os modelos das duas rodadas anteriores continuam preservados no servidor.

Depois da EfficientNet-B0 com semente 42, a sequência definida é ResNet50 de semente 42, EfficientNet-B0 de semente 43 e ResNet50 de semente 43. São 21 treinos adicionais, um modelo por mapa. Isso permite comparar arquiteturas com o mesmo critério e observar a sensibilidade à semente. A execução pode levar muitas horas, além das esperas por recursos da placa compartilhada.

O executor verifica que cada protocolo informa explicitamente todos os parâmetros. Ele salva uma cópia do TXT, a configuração da máquina com caminhos absolutos e o manifesto. O resumo é atualizado após cada mapa. Um teste interrompido continua disponível para diagnóstico.

O teste sintético com EfficientNet-B0 passou pelas duas fases em CPU e reproduziu os escores após carregar o modelo salvo. O teste de seleção força EER e min t-DCF a preferirem épocas diferentes e verifica que o checkpoint principal e a parada seguem o min t-DCF. Após acrescentar a validação dos protocolos, os 26 testes passaram localmente e no serra2. A conferência da fila usa subprocessos simulados para verificar separação das saídas, caminhos e sequência. Isso valida a organização, mas não demonstra melhora na classificação.

A fila foi instalada no serra2 em 30/12/2026 às 13h42, na sessão tmux p1-arquiteturas-2019. O diretório é ~/p1-arquiteturas-2019-3012/, com config.txt, executar.sh e fila.log. Cada modelo salva seus artefatos em efficientnetb0-<tipo>/. O processo de resumo grava comparacao_dev.csv após os sete concluírem. O teste rápido com CQT precede os treinos completos. O código da execução é o commit 02b3260.

A sequência adicional foi instalada e conferida no serra2 às 13h49 de 30/12/2026. A sessão tmux `p1-protocolos-2019` aguarda o marcador `~/p1-arquiteturas-2019-3012/concluido`. Depois executa os três protocolos restantes, sequencialmente, usando o código isolado no commit `f7f7723`, sob `~/p1-protocolos-2019-3012/codigo/`. O checkout do treino atual permaneceu em `02b3260`. O arquivo `~/p1-protocolos-2019-3012/fila.log` registra a espera e o andamento. Cada protocolo tem seu log e suas saídas em `resultados/<protocolo>/execucao_01/`, incluindo `resumo_dev.csv` e o marcador final `concluido.json`.

Na consulta, a primeira EfficientNet-B0 com CQT estava treinando. A GPU 0 apresentava 19.824 MiB usados no total, incluindo os demais usuários, e 4.289 MiB livres. O processo mantém teto de 8 GiB, lote 32 e tempo ativo alvo de 70%. Os testes seguintes aguardam memória disponível e baixa utilização antes de iniciar cada modelo. Uma falha interrompe a sequência para preservar os registros.

Na instalação da fila ainda não havia resultado completo desta rodada. Em 31/12/2026, os primeiros 19 treinos concluídos foram conferidos e registrados no [capítulo de resultados parciais](15-resultados-parciais-2019.md), incluindo os sete mapas das duas arquiteturas com semente 42. A comparação de canais e a repetição com semente 43 continuam em andamento. Ao terminar, reproduzir os dois critérios a partir dos escores dev restantes e consolidar as comparações por mapa. Duas sementes ajudam a observar a variabilidade, mas são insuficientes para uma estimativa precisa dela.
