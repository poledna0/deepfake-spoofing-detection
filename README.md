# deepfake-spoofing-detection
Repository for two distinct research projects on latent representations for deepfake and audio spoofing detection, sharing a common codebase with project-specific adaptations.

## ASVspoof PA · detecção de replay

Investigamos se modelos especializados em diferentes condições acústicas reconhecem ataques de replay em ambientes desconhecidos. Já geramos os sete mapas por áudio e analisamos os protocolos de 2019. O [primeiro treino da P1 com STFT e ResNet50](docs/10-treino-p1.md) está implementado. A medição com os dados completos aguarda a transferência para a máquina de treino.

**[Abrir a documentação completa](docs/README.md)**

- Para estudar, comece pelos [fundamentos](docs/01-fundamentos.md) e pela [galeria dos sete mapas](docs/02-espectrogramas.md).
- Para reproduzir o trabalho, consulte a [conversão](docs/03-conversao.md), os [catálogos](docs/04-catalogos.md) e o [carregamento](docs/05-tensorflow.md).
- Para a reunião, abra o [plano experimental](docs/07-plano-experimental.md) e o [roteiro de apresentação](docs/09-apresentacao.md).
