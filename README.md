# Perceptron em Astros Luminosos

Prova de conceito para a disciplina de Inteligência Artificial (IFC Videira). Um Perceptron implementado manualmente classifica recortes de 7x7 pixels como candidata a estrela (1) ou ruído (0). Ele é comparado a um limiar simples (`max > 200`).

## Como funciona

- **Atributos:** brilho máximo, média, desvio padrão e contraste centro-borda (`symmetry`).
- **Modelo:** um neurônio, taxa de aprendizado 0,1 e limite de 200 épocas.
- **Avaliação:** 5-fold estratificado e agrupado, com 10 repetições, na imagem 1; teste de generalização nas imagens 2 a 5.

## Como executar

Na pasta principal do repositório:

```bash
pip install numpy opencv-python scikit-learn matplotlib
python experimentos.py
```

Os resultados são gravados em `resultados/`.

## Arquivos

- `experimentos.py`: Perceptron, baseline e experimentos.
- `images/`: fotos usadas.
- `detectar_hotspots.py`: detector separado, não usado nos resultados do diário.

## Resultados (imagem 1, σ = 15)

| Modelo | Acurácia média |
|---|---|
| Limiar `max > 200` | 68,9% |
| Perceptron | 93,9% |

Na imagem 3, os dois modelos tiveram médias próximas no teste de generalização (71,5% e 72,5%).

## Limitações

- As candidatas a estrela são rotuladas automaticamente pelo brilho, sem revisão manual.
- Parte do ruído é sintética; raios cósmicos e *hot pixels* reais não foram testados.
- O treino não convergiu dentro de 200 épocas.
- A vantagem do Perceptron vem principalmente da rejeição do ruído sintético. Nas imagens 3 a 5, o limiar reconheceu mais candidatas a estrela.
