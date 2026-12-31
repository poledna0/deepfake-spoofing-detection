# P1 · Complementaridade dos erros

Para reconstruir um par a partir dos escores originais e exportar todos os IDs de cada categoria, use o módulo `explicar_par`. O [guia passo a passo](../../docs/17-como-reproduzir-cada-numero.md) apresenta o comando completo, o exemplo fictício e a matriz real de contagens. A reconstrução confere também a origem dos dados e a tabela agregada.

O [guia explicado](../../docs/16-complementaridade-dos-erros.md) apresenta a pergunta, os cálculos, as limitações e a relação com P2 e P3. Este módulo analisa escores dev já salvos, sem importar TensorFlow, carregar pesos ou gerar novas predições na GPU.

## Executar

Copie config.exemplo.txt, ajuste as pastas dos checkpoints completos e execute na raiz do projeto. Todos os modelos devem ter os mesmos catálogos de treino/dev, grupo, IDs e referência ASV. Uma linha em modelos representa um checkpoint principal.

~~~bash
python -m experimentos.p1_complementaridade_2019.analisar --config /caminho/modelos.txt --saida /caminho/analise/execucao_01
~~~

Use uma pasta nova. Os caminhos relativos no TXT seguem a pasta dele; ~ representa o home da conta. A saída pode ficar sob experimentos/saida/, ignorada pelo Git. Apenas checkpoints cujo treinamento já encerrou devem ser incluídos. O código verifica a coerência dos escores, mas não consegue descobrir sozinho se outra sessão ainda está treinando naquele diretório.

## Arquivos gerados

| Arquivo | Conteúdo |
| --- | --- |
| modelos.csv | Métricas oficiais reproduzidas, limiar aplicado e erros por classe |
| pares.csv | Erros comuns e exclusivos, Jaccard e redução ideal de erros para cada par e classe |
| condicoes.csv | Contagem de erros por modelo e condição acústica, com o mesmo limiar dev |
| predicoes_dev.csv | Decisões binárias alinhadas por ID, para localizar os exemplos |
| manifesto.json | Hashes dos escores e resumos, commits de origem, grupo e regra do limiar |
| config-origem.txt | Cópia do TXT de entrada |
| concluido.json | Confirmação de que a análise terminou e quantos modelos e áudios utilizou |

Os escores devem ter sentido consistente: logit_spoof maior indica replay; escore_cm é seu negativo. A análise alinha por ID e rejeita duplicatas, divergências de rótulos ou metadados, mistura de desenvolvimento com avaliação, referências ASV diferentes e métricas que não reproduzem o resumo salvo. Os arquivos de origem precisam continuar iguais até o final. Uma falha não produz marcador de conclusão e preserva a saída parcial para diagnóstico.

O limiar minimiza o custo dev entre os limiares aplicáveis, sem separar exemplos com o mesmo escore. O min t-DCF oficial é informado separadamente. A distinção evita tratar pontos internos a um empate da curva oficial como decisões binárias realizáveis.

Essa análise compara os modelos atuais, todos treinados no mesmo grupo. A criação de especialistas treinados em condições distintas continua pendente para P2 e P3. O módulo não faz seleção automática de experts, votação, treinamento de gate ou avaliação do PA 2021.
