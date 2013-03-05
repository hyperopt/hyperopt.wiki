[SciPy2013 Abstract submission](http://conference.scipy.org/scipy2013/speaking_submission.php)

# Abstract

Most machine learning algorithms have hyperparameters that have a strong effect on end-to-end system performance, and adjusting hyperparameters to optimize that end-to-end performance can be a daunting task. Hyperparameters come in many varieties: continuous-valued ones with and without bounds, discrete ones that are either ordered or not, and conditional ones that do not even always apply (e.g., the parameters of an optional pre-processing stage). When we consider the parameters governing the pre-processing of data together with the configuration of one or more potential learning algorithms, it is easy for a full system to include tens or even hundreds of hyperparameters. Typically, the optimization of hyperparameters is carried out before-hand by  domain experts on unrelated problems, or manually for the problem at hand with the assistance of grid search. However, when dealing with more than 3 or 4 hyperparameters, the standard practice of manual search with grid refinement is so inefficient that even random search has been shown to be competitive with domain experts.

There is a strong need for better hyperparameter optimization algorithms (HOAs) for two reasons:

1. HOAs formalize the practice of model evaluation, so that benchmarking experiments can be reproduced at later dates, and by different people.

2. Learning algorithm designers can deliver flexible fully-configurable implementations to non-experts (e.g. deep learning systems), so long as they also provide a corresponding HOA.

Effective HOAs are available, based on Sequential Model-Based Optimization (aka Bayesian Optimization) techniques, but there are very few libraries (across all languages) that provide a suitable abstraction barrier.  That is why I implemented the [hyperopt](http://jaberg.github.com/hyperopt) library, which provides algorithms for hyperparameter optimization by defining a protocol for communication between (a) the description of a hyperparameter search space, (b) a hyperparameter evaluation function, and (c) a search algorithm.

