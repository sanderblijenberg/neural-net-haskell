module Main
where

import Predict
import Fit
import NormalizedData
import Data.Maybe
import Data.List

-- Classify network outputs and show which correct
evaluate nn test ans = zipWith correct ans $ (\x -> last $ predict x nn) <$> test
  where correct a b = classify a == classify b
        classify output = fromMaybe (error "Classification error") $ elemIndex (maximum output) output

-- Taking this random network of one layer containing 5 neurons and 3  neurons in the output layer
randomNetwork :: NeuralNetwork
randomNetwork =
  [[(0, [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.9]), (0, [0.3, 0.1, 0.5, 0.3, 0.2, 0.1, 0.9]), (0, [0.1, 0.2, 0.5, 0.3, 0.2, 0.1, 0.9]), (0, [0.8, 0.2, 0.5, 0.3, 0.2, 0.1, 0.1]), (0, [0.2, 0.2, 0.5, 0.3, 0.2, 0.1, 0.1])],
          [(0, [0.3, 0.5, 0.9, 0.7, 0.7]), (0, [0.3, 0.5, 0.9, 0.7, 0.7]), (0, [0.3, 0.5, 0.9, 0.7, 0.7])]]

-- Random numbers from 0 - 209 for random subsampling
rns :: [Int]
rns = [136, 7, 49, 68, 156, 196, 208, 164, 9, 69, 175, 124, 113, 8, 190, 41, 155, 81, 103, 202]

-- Randome subsampling to creat train and test data respectively
randomSubsample :: [Int] -> (([[Double]],[[Double]]), ([[Double]],[[Double]]))
randomSubsample rns = ( (dataLearn \\ fst testSet, dataAns \\ snd testSet) , testSet )
  where testSet = ((dataLearn!!)<$>rns, (dataAns!!)<$>rns)

trainSet, testSet :: ([[Double]],[[Double]])
trainSet = fst $ randomSubsample rns
testSet = snd $ randomSubsample rns

-- Accuracy of randomNetwork is 7/20 (random) on the training set
accuracyBefore = uncurry (evaluate randomNetwork) testSet

-- Training the network on the training set
trainedNetwork :: NeuralNetwork
trainedNetwork = epoch 800 0.2 (fst trainSet) (snd trainSet) randomNetwork

-- After training accuracy is 16.20 (pretty good)
accuracyAfter = uncurry (evaluate trainedNetwork) testSet

main = print accuracyAfter
