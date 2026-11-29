# Automatic Differentiation Engine from Scratch

A small reverse-mode automatic differentiation (backpropagation) engine written in plain Python, used to train a neural network on the Iris dataset. PyTorch is used **only** to verify that the gradients are correct.

## What's inside

- **Autodiff engine:** a `Value` class that stores data, gradient, parents and local derivatives. `backward()` applies the chain rule through the computation graph.
- **Neural network:** an MLP built entirely from `Value` operations, with softmax cross-entropy loss.
- **Verification:** comparison with PyTorch and a numerical gradient check (before and after training).
- **Experiments:** SGD with momentum, Adam, cosine learning-rate decay, L2 regularisation, tanh vs ReLU, hidden layer size, and an ensemble of 5 networks.
- **Visualisation:** the computation graph of a single neuron, with data and gradients.

## Results

| Check / experiment | Result |
|---|---|
| Engine vs PyTorch (test expression) | gradients agree to 10 decimal places |
| Gradient check, 139 parameters, before training | passed (max relative error 5.57e-08) |
| Gradient check, 139 parameters, after training | passed (max relative error 2.45e-08) |
| 4-8-8-3 network, single test split (30 flowers) | 93.3% accuracy |
| 5-fold CV (repeated twice), six settings | 95.3% to 96.7% (std about 3%) |
| Ensemble of 5 networks, test split | 96.7% accuracy |

The differences between settings are smaller than the spread between folds, so no setting is clearly better. All test-set mistakes are between *versicolor* and *virginica*.

![Training loss](images/training_loss.png)
![Confusion matrix](images/confusion_matrix.png)
![Computation graph of one neuron](images/computation_graph.png)

## How to run

1. Install the [Graphviz](https://graphviz.org/download/) program (needed for the computation graph).
2. Install the Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebook and run all cells from top to bottom:
   ```bash
   jupyter notebook Autodiff_Engine.ipynb
   ```

Note: the cross-validation cell (section 13) takes several minutes.
