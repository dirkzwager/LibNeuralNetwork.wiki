Welcome to the LibNeuralNetwork wiki!

# Unsupervised Neural Networks
## Kohonen Neural Network
Kohonen Neural Networks or Self Organizing Map (SOM) are related to Feedforward Neural Networks which is discussed later on. The library offers several ways to train SOM. 

A SOM can be trained with two different types of functions that determine the similarity between the input vector Vi and the Best Matching Unit (BMU) Wv (or weight vector of a neuron). One is the inner-product between the two vectors, the other is by measuring the distance between these to vectors. The difference is a little subtle but essentially the dot-product computes similarity between two vectors and the distance between two vectors is a measure of difference.

The library also contains two different functions to update the weights of the BMU and its neighbours. The first one is where the degree to which the weights of a neuron in the neighbourhood of a BMU are updated decreases linearly as the Euclidian distance between a neuron and the BMU increases. The second approach to update the weights of a BMU and it's neighbours is by using a mexican hat function to determine the degree to which the these weigths are updated.

Lastly LibNeuralNetwork also provides the possibility to define a torodial grid where opposite edges are connected.

# Supervised Neural Networks
## Feedforward Neural Network
Feedforward Neural Networks are historically very important types of Neural Networks and come in several forms like for example Single Layer and Mulilayer Perceptrons. LibNeuralNetwork allows you to define a Multilayer Perceptron Network and train it using the delta rule. 

## Simple Recurrent Neural Network

