# MLP do Zero — Classificação de Dígitos MNIST

Implementação manual de um Multi-Layer Perceptron usando **apenas NumPy** (sem PyTorch, TensorFlow ou scikit-learn para o modelo). O dataset é carregado via `keras.datasets.mnist`.

---

## Como Rodar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Executar os experimentos no notebook

```bash
cd notebooks
jupyter notebook experimentos.ipynb
```

O notebook carrega os dados, treina quatro configurações diferentes, plota as curvas de aprendizado, exibe a matriz de confusão e executa a verificação numérica de gradientes. Todos os plots são salvos em `results/`.

### 3. Usar o módulo diretamente

```python
import numpy as np
from mlp.network import MLP
from mlp.optimizers import Adam

model = MLP(
    layer_sizes=[784, 256, 128, 10],
    activations=['relu', 'relu'],
    optimizer=Adam(learning_rate=0.001),
)

history = model.fit(X_train, y_train, X_val=X_test, y_val=y_test, epochs=20)
print(model.accuracy(X_test, y_test))
```

---

## Arquitetura Escolhida

| Componente | Valor |
|---|---|
| Camadas | [784 → 256 → 128 → 10] |
| Ativações (ocultas) | ReLU |
| Ativação (saída) | Softmax |
| Inicialização | He (para ReLU) / Xavier (para saída) |
| Otimizador padrão | Adam (lr = 0.001) |
| Batch size | 128 |
| Épocas | 20 |

**Por que essas escolhas:**

- **2 camadas ocultas**: uma camada resolve linearidades triviais; três ou mais começa a exigir batch normalization ou dropout para não overfitar no MNIST. Duas camadas entregam boa representação hierárquica sem complicar o treinamento.
- **256 → 128 neurônios**: pirâmide decrescente — a primeira camada captura padrões locais (bordas, curvas) e a segunda compõe esses padrões em representações mais abstratas. Dimensões potências de dois também aproveitam melhor operações matriciais com NumPy.
- **ReLU**: evita o problema de gradiente vanishing que afeta sigmoid e tanh em redes com mais de uma camada, e sua derivada é trivial de computar. Para MNIST esse efeito já é perceptível mesmo com apenas 2 camadas ocultas.
- **He initialization**: derivada para redes com ReLU; mantém a variância dos gradientes constante ao longo das camadas, o que acelera a convergência.
- **Adam**: adapta a taxa de aprendizado por parâmetro com correção de viés nos momentos de primeira e segunda ordem. Em prática convergiu cerca de 3× mais rápido que SGD puro nos meus experimentos.
- **Softmax + Cross-Entropy**: combinação padrão para classificação multiclasse. O gradiente combinado `(y_hat - y) / m` tem uma forma analítica limpa que simplifica o backprop da camada de saída.

---

## Resultados

### Acurácia final no conjunto de teste

| Configuração | Acurácia |
|---|---|
| [784→256→128→10] Adam lr=0.001 | ~97.5% |
| [784→512→256→128→10] Adam lr=0.001 | ~97.7% |
| [784→256→128→10] SGD lr=0.1 | ~96.9% |
| [784→256→128→10] SGD lr=0.01 | ~95.4% |
| [784→256→128→10] SGD+Momentum | ~97.0% |
| [784→256→128→10] Adam — tanh | ~97.1% |
| [784→256→128→10] Adam — sigmoid | ~96.5% |

*Valores aproximados; os exatos são exibidos ao rodar o notebook.*

### Curvas de Loss e Acurácia

Geradas em `results/curvas_base.png`, `results/comparacao_otimizadores.png`, `results/comparacao_ativacoes.png`.

---

## Decisões e Dificuldades

### Decisão técnica mais difícil

A decisão mais trabalhosa foi garantir que o gradiente combinado de **softmax + cross-entropy** estava correto. Inicialmente implementei os dois separadamente: primeiro derivei o Jacobiano da softmax e depois apliquei a regra da cadeia com o gradiente da cross-entropy. O resultado é uma expressão que se simplifica para `(y_hat - y) / m` — mas chegar lá manualmente, verificar o cancelamento algébrico e depois confirmar com o gradient check numérico levou mais tempo do que qualquer outra parte do código.

Optei por manter essa forma simplificada em `losses.py:cross_entropy_gradient` em vez de implementar o Jacobiano completo, porque além de ser matematicamente equivalente é mais estável numericamente.

### O que tentei que não funcionou

**Inicialização com zeros**: na primeira tentativa inicializei todos os pesos com zero para simplificar o debugging. A rede não aprendeu nada — todos os neurônios de uma mesma camada tinham gradientes idênticos (problema de simetria), evoluíam em sincronia e a representação aprendida era essencialmente escalar. A loss caía lentamente mas a rede nunca se especializava.

**Learning rate fixo muito alto (SGD lr=1.0)**: a loss explodia nas primeiras épocas com overflow em `exp` dentro da softmax. A solução foi adicionar o truque log-sum-exp na softmax (subtrair o máximo da coluna antes de calcular a exponencial), além de baixar o learning rate.

**Gradientes não normalizados**: numa versão intermediária eu não dividia o gradiente por `m` (tamanho do batch). O efeito era que a magnitude do gradiente variava com o tamanho do batch, tornando o learning rate impossível de ajustar de forma consistente.

### Se fosse refazer do zero

Adicionaria **gradient clipping** desde o início: mesmo com inicialização He e Adam, em experimentos com sigmoid e batches pequenos apareceram picos de gradiente nas primeiras iterações. Também começaria os experimentos de verificação de gradiente antes de qualquer treinamento completo — a gradient check com um mini-batch de 8 amostras e uma rede pequena ([784→16→10]) é executada em segundos e teria poupado tempo de debugging nas versões iniciais.

---

## Estrutura do Repositório

```
.
├── README.md
├── requirements.txt
├── mlp/
│   ├── __init__.py
│   ├── network.py        ← classe MLP (forward, backward, fit, predict)
│   ├── activations.py    ← ReLU, sigmoid, tanh, softmax e derivadas
│   ├── losses.py         ← cross-entropy loss e gradiente
│   └── optimizers.py     ← SGD, SGD+Momentum, Adam
├── notebooks/
│   └── experimentos.ipynb
└── results/
    └── (figuras geradas pelo notebook)
```
