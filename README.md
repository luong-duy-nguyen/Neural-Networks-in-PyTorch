# Neural Networks in PyTorch

Fuel-efficiency regression, airplane-vs-car image classification, and financial news sentiment with FinBERT.

## Question
How do you build, train and debug a neural network in PyTorch? And can a pretrained language model score venture-capital news well enough to be used as a feature in a startup funding model?

## Data
- **Auto MPG** ([CSV](https://raw.githubusercontent.com/plotly/datasets/refs/heads/master/auto-mpg.csv)): 396 cars, 6 features (cylinders, displacement, horsepower, weight, acceleration, model year). Target: MPG.
- **CIFAR-10** ([source](https://www.cs.toronto.edu/~kriz/cifar.html)): the 10,000 training images of airplanes and cars (32×32 colour).
- **FinBERT** ([ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)): a pretrained financial sentiment model, tested on two real VC news headlines.

## Method
1. A one-feature network (horsepower → 100 → MPG), using SGD with a learning rate of 0.01.
2. A deeper network on all 6 scaled features (128 → 64 → 32), using SGD with a learning rate of 0.001.
3. An image classifier (3,072 → 1,000 → 500 → 1 sigmoid, about 3.6M weights), using the Adam optimizer, binary cross-entropy loss and mini-batches of 64.
4. The Hugging Face `pipeline` with FinBERT, for sentiment.

## Key findings (training data)
| Model | Result |
|---|---|
| One feature, unscaled, lr 0.01 | Diverged: MSE rose from 2,344 to 5.75 million |
| All features, scaled, lr 0.001 | MSE fell from 610 to 16.9 (about 4.1 MPG of error) |
| Airplane vs car classifier | Loss fell from 0.51 to 0.00002 |
| FinBERT | $400M Series B headline: positive (0.62). VC warning about AI losses: negative (0.82) |

Scaling the features and lowering the learning rate turned a model whose error exploded into one that learned.

## Limits
- All Part 1 to 3 results are **training** losses. No test set was held out, and the near-zero image loss may mean overfitting.
- Features were scaled with one overall mean and standard deviation, not one per column.
- FinBERT was trained on public-market news and was less confident on startup news. Two headlines are only a demo.

## Next steps
Evaluate on held-out data (including the CIFAR-10 test split), scale each feature separately, and score a full set of startup headlines with FinBERT as a feature for funding prediction.

## Files
- `neural_networks_pytorch.ipynb`: the full analysis, with outputs. Runs in Google Colab; the CIFAR training takes a few minutes on CPU.

## Tools
Python, PyTorch, torchvision, Hugging Face Transformers, pandas, matplotlib, seaborn, Google Colab.
