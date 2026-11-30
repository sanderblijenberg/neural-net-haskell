module Fit
where
import Predict
import Data.Foldable
import Data.List

sigmoidPrime x = x * (1-x)

loss :: Double -> Double -> Double
loss ideal actual = (ideal - actual) * sigmoidPrime actual

err :: [Double] -> (Double, [Double]) -> Double
err prev (actual, weights) = sum $ zipWith (\a b -> a * b * sigmoidPrime actual) weights prev

elayer :: (Layer, [Double]) -> [Double] -> [Double]
elayer (bw, a) prev = map (err prev) $ zip a $ transpose $ snd <$> bw

backProp :: [Double] -> [[Double]] -> NeuralNetwork -> [[Double]]
backProp ideal actuals nn = scanr elayer (zipWith loss ideal final) (zip (tail nn) partial)
  where (partial, final) = (tail $ init actuals, last actuals)

evolve :: Double -> [[Double]] -> [[Double]] -> NeuralNetwork -> NeuralNetwork -- learning rate, errors, outputs, neural network
evolve lr errors actuals = zipWith3 (\e a n -> zipWith (updateP a) e n) errors actuals
  where updateP :: [Double] -> Double -> (Double, [Double]) -> (Double, [Double])
        updateP acts e (bias, weights) = (lr * e + bias, zipWith (\a w -> lr * a * e + w) acts weights)

onlineLearning :: Double -> [[Double]] -> [[Double]] -> NeuralNetwork -> NeuralNetwork
onlineLearning lr example answer nn = foldl' (\n (x, y) -> learn lr x y n) nn $ zip example answer

learn :: Double -> [Double] -> [Double] -> NeuralNetwork -> NeuralNetwork
learn lr input ideals nn = evolve lr (backProp ideals prediction nn) prediction nn
  where prediction = predict input nn

epoch :: Int -> Double -> [[Double]] -> [[Double]] -> NeuralNetwork -> NeuralNetwork
epoch amount lr example answer nn = foldl' (\n (x, y) -> onlineLearning lr x y n) nn $ replicate amount (example, answer)

stochasticgd :: Double -> [[Double]] -> [[Double]] -> NeuralNetwork -> NeuralNetwork
stochasticgd lr example answer nn = uncurry (evolve lr) (foldl1' combine $ zipWith (errors nn) example answer) nn
  where combine (a, b) (x, y) = (((zipWith.zipWith) (+)) a x, ((zipWith.zipWith) (+)) b y)
        errors nn ex ans = (backProp ans prediction nn, prediction)
          where prediction = predict ex nn
