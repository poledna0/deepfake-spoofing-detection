# deepfake-spoofing-detection

Código e documentação da investigação de representações, modelos e generalização na detecção de ataques de replay com ASVspoof PA.

Título da pesquisa: **MODELAGEM DE REPRESENTAÇÕES LATENTES PARA DETECÇÃO DE ATAQUES DE AUDIO SPOOFING**. O [plano de estudos em sequência](docs/19-plano-de-estudos.md) organiza a base necessária para compreender e apresentar o trabalho.

## ASVspoof PA · detecção de replay

Investigamos se modelos especializados em diferentes condições acústicas reconhecem ataques de replay em ambientes desconhecidos. Já geramos os sete mapas por áudio e analisamos os protocolos de 2019. A primeira rodada com os sete mapas já foi concluída no servidor. A rodada com ajuste completo terminou para os sete modelos, e todos melhoraram. A CQT reduziu o EER de validação de 4,33% para 1,87%. Consulte os [resultados e suas limitações](docs/11-resultados-piloto.md) e o [guia de execução](docs/10-treino-p1.md).

**[Abrir a documentação completa](docs/README.md)**

- Para estudar, comece pelos [fundamentos](docs/01-fundamentos.md) e pela [galeria dos sete mapas](docs/02-espectrogramas.md).
- Para reproduzir o trabalho, consulte a [conversão](docs/03-conversao.md), os [catálogos](docs/04-catalogos.md) e o [carregamento](docs/05-tensorflow.md).
- Para a reunião, abra o [plano experimental](docs/07-plano-experimental.md) e o [roteiro de apresentação](docs/09-apresentacao.md).

A [linha do tempo](docs/12-linha-do-tempo.md) explica as decisões e a ordem dos experimentos. A [avaliação inicial de generalização em 2019](docs/13-generalizacao-2019.md) terminou. A rodada seguinte compara arquiteturas, sementes e canais; a [consulta de 01/01](docs/20-acompanhamento-2027-01-01.md) registra 38 treinos completos e quatro pendentes por indisponibilidade do ambiente da GPU. A [análise dos erros](docs/16-complementaridade-dos-erros.md) investiga diversidade entre os modelos. O [passo a passo de reprodução](docs/17-como-reproduzir-cada-numero.md) explica de onde vêm os números e como conferir os IDs.
