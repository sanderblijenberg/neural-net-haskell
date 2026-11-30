# A neural network in plain Haskell

A feed-forward neural network with backpropagation, written from scratch in Haskell without a matrix or machine learning library. It was my final project for the Data Mining course at Radboud University in 2019, with the report "Neural Networks from a Functional Perspective".

The point of the project is the shape of the algorithm, not the speed. Prediction is a left scan over the layers. Backpropagation is a right scan over the same layers. The two mirror each other, and the whole algorithm fits in eleven short functions.

## What is in it

| File | Contents |
|---|---|
| `Predict.hs` | The network type and the forward pass |
| `Fit.hs` | Backpropagation, the weight update, online learning and epochs |
| `Control.hs` | The demo: a fixed start network, a train and test split, accuracy before and after training |
| `NormalizedData.hs` | The UCI seeds dataset (210 wheat kernels, 7 features, 3 varieties), normalised |

## Ideas worth a look

- **The forward pass is a scan.** `predict input = scanl' layer input` in `Predict.hs`. It keeps the output of every layer, because training needs them.
- **Backpropagation is the same scan in the other direction.** `backProp` in `Fit.hs` uses `scanr` over the layers, starting from the error of the output layer.
- **Training is a fold.** `onlineLearning` folds the training examples into the network one at a time. `epoch` repeats that.
- **Any number of layers and neurons.** A network is a list of layers, a layer is a list of `(bias, weights)`.

## Result

The demo trains a network with one hidden layer of five neurons for 800 epochs at a learning rate of 0.2, on 190 kernels, and tests on 20 held-out kernels. Rerun in November 2026 with GHC 9.4.7: the start network classifies 7 of 20 correctly, which is about chance for three classes, and the trained network 17 of 20. The report from 2019 also gives 17; the comment in `Control.hs` still says 16.

## Running it

Load `Control.hs` in GHCi and evaluate `accuracyBefore` and `accuracyAfter`, or compile it with `ghc -O1 Control.hs` and run it (about two seconds). Each result is a list of 20 booleans, one per test kernel.

## Data and licence

`NormalizedData.hs` contains the seeds dataset, normalised: M. Charytanowicz, J. Niewczas, P. Kulczycki, P. Kowalski and S. Lukasik, *Seeds*, UCI Machine Learning Repository (2010), https://doi.org/10.24432/C5H30K, licensed under CC BY 4.0. The MIT licence of this repository covers the code, not that dataset.

## How this was written

By hand, in 2019, without AI tools. The data was normalised with a short Python script that is not part of this repository.
