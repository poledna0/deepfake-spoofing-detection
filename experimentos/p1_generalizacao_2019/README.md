# P1 · Generalização no PA 2019

**Pergunta.** Com os modelos já escolhidos em desenvolvimento, quanto muda o erro ao avaliar novas combinações de tamanho de sala, reverberação e distância?

Esta etapa atende ao pedido do orientador de comparar condições conhecidas e inéditas. Usa os sete mapas da rodada com ajuste completo. Os modelos são carregados apenas para inferência. O [protocolo detalhado](../../docs/13-generalizacao-2019.md) explica os controles e as métricas.

## Arquivos

- avaliar.py prepara o manifesto, executa um modelo por processo e consolida a tabela.
- config.exemplo.txt lista os sete checkpoints, os CSVs, a pasta dos mapas e os recursos da GPU.
- ../testes/test_generalizacao.py verifica o limiar fixo, a detecção de arquivos alterados e a inferência seguida da consolidação em CPU.

Execute os comandos na raiz do repositório. Copie config.exemplo.txt para uma pasta local ignorada, ajuste os caminhos e prepare uma saída nova.

```bash
python -m experimentos.p1_generalizacao_2019.avaliar --config experimentos/saida/generalizacao.txt --saida experimentos/saida/p1_generalizacao_2019/grupo_0/execucao_01 --preparar
python -m experimentos.p1_generalizacao_2019.avaliar --config experimentos/saida/generalizacao.txt --saida experimentos/saida/p1_generalizacao_2019/grupo_0/execucao_01
```

O primeiro comando confere o protocolo e congela o manifesto com os sete modelos antes dos resultados de teste. O segundo executa a sequência. A cada processo encerrado, a memória CUDA é liberada pelo sistema. O comando aguarda se a GPU tiver menos que a cota configurada mais 4 GiB livres ou utilização de pelo menos 20%.

Cada tipo contém escores_vistas.csv, escores_ineditas.csv e os resumos metricas_vistas.json e metricas_ineditas.json. O arquivo comparacao.csv reúne desenvolvimento, condições vistas e inéditas e a degradação em pontos percentuais. O arquivo condicoes.csv reúne as métricas de cada combinação acústica em formato tabular.

Para retomar após uma interrupção entre modelos, repita o segundo comando. Os tipos concluídos com o mesmo manifesto são preservados. Uma pasta parcial interrompe a retomada para investigação. Uma trava em_execucao evita duas filas simultâneas. Se o processo for encerrado abruptamente, confira a ausência de um processo ativo antes de remover a trava. Para repetir uma avaliação parcial, use uma saída nova com o mesmo protocolo.

Os [resultados](../../docs/13-generalizacao-2019.md#resultados) serão atualizados após a execução completa e a conferência dos escores no servidor.
