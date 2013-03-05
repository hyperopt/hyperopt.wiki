[SciPy2013 Abstract submission](http://conference.scipy.org/scipy2013/speaking_submission.php)

# Abstract

Most machine learning algorithms have hyperparameters that have a strong effect on end-to-end system performance, and adjusting hyperparameters to optimize that end-to-end performance can be a daunting task. Hyperparameters come in many varieties--continuous-valued ones with and without bounds, discrete ones that are either ordered or not, and conditional ones that do not even always apply (e.g., the parameters of an optional pre-processing stage)--so conventional continuous and combinatorial optimization algorithms either do not directly apply, or else operate without leveraging structure in the search space. Typically, the optimization of hyperparameters is carried out before-hand by  domain experts on unrelated problems, or manually for the problem at hand with the assistance of grid search. However, when dealing with more than 3 or 4 hyperparameters, the standard practice of manual search with grid refinement is so inefficient that even random search has been shown to be competitive with domain experts.

There is a strong need for better hyperparameter optimization algorithms (HOAs) for two reasons:

1. HOAs formalize the practice of model evaluation, so that benchmarking experiments can be reproduced at later dates, and by different people.

2. Learning algorithm designers can deliver flexible fully-configurable implementations to non-experts (e.g. deep learning systems), so long as they also provide a corresponding HOA.

Effective HOAs are available, based on Sequential Model-Based Optimization (aka Bayesian Optimization) techniques, and they are (or will be) provided by the [hyperopt](http://jaberg.github.com/hyperopt) library. Hyperopt defines a protocol for communication between (a) the description of a hyperparameter search space, (b) a hyperparameter evaluation function, and (c) a search algorithm. This protocol makes it possible to provide generic HOAs (such as the bundled "TPE" algorithm) that work for a wide range of search problems. Specific machine learning algorithms (or algorithm families) are implemented as hyperopt search spaces in related projects: [Deep Belief Networks](XXX), [Convolutional Vision Architectures](XXX), and [scikit-learn classifiers](XXX).