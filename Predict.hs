module Predict
where
import Data.List
import Data.Maybe

type Layer = [(Double, [Double])]
type NeuralNetwork = [Layer]

sigmoid x = 1 / (1 + (exp 1)**negate x)

perceptron :: [Double] -> (Double, [Double]) -> Double
perceptron prev (bias, weights) = sigmoid $ sum $ bias : zipWith (*) prev weights

layer :: [Double] -> Layer -> [Double]
layer prev = map (perceptron prev)

predict :: [Double] -> NeuralNetwork -> [[Double]]
predict input = scanl' layer input

regress :: NeuralNetwork -> [Double] -> Double
regress nn i = head $ last $ predict i nn

classify :: NeuralNetwork -> [Double] -> Int
classify nn i = fromMaybe (error "Classification error") $ elemIndex (maximum ouputLayer) ouputLayer
  where ouputLayer = last $ predict i nn
