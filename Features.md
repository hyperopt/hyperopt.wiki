What `hyperopt` does
====================

Hyperopt is software for optimizing the configuration of long-running
non-differentiable functions (e.g. 10 min to 24 hours).
Personally, I use it to optimize the hyper-parameters of machine learning algorithms.

Some of the optimization algorithms in `hyperopt` can deal with noisy functions
(also known as contextual bandits) whose domains are not necessarily vector spaces, but might
include discrete axes, bounds, and *conditional parameters* that often arise in algorithm configuration.

Hyperopt is meant to be used in one of two ways:

* as a tool for optimizing functions
* as a platform for studying algorithms for hyper-parameter optimization

Using `hyperopt` to optimize a function
---------------------------------------

The library provides a simple language for expressing probabilistic grammars
over configurations. That language is generic, so that the optimization
algorithms
can operate on a range of configuration problems.

To get a rough idea of how to optimize a function with `hyperopt`, you can
think of the process as follows:

1. Create a Python file with a class that inherits from `hyperopt.Bandit`.
2. Place two things in that class:
   * an attribute that describes the configuration grammar
   * a Python staticmethod that evaluates samples from that grammar
3. Run a mongod database process somewhere visible to the computers (compute nodes) that will
   perform the search.
4. Run `hyperopt-mongo-worker` process on each compute node
5. Run one `hyperopt-mongo-search` process, telling it the location of your
   `Bandit` subclass
   (the problem to solve) and the search algorithm to employ.

The `hyperopt-mongo-search` process will insert jobs into the mongo database, and the
`hyperopt-mongo-worker` processes will do those jobs and record the result in the database.
`hyperopt-mongo-search` will monitor the database, and as results come in,
it will schedule new jobs which explore the configuration space and optimize the function.

This sequence of steps is explained in more detail in the
[tutorial](Tutorial).


Using `hyperopt` to test optimization algorithms
------------------------------------------------

The `hyperopt` library provides a number of implementations of machine
learning algorithms.
These algorithms expose numerous hyper-parameters using the standard  `hyperopt`
configuration grammar.
These implementations can be used to evaluate new hyper-parameter optimization
algorithms.

To learn more about how to add an optimization algorithm to `hyperopt`,
see [code architecture](Design).

Features
========

 * Distributed parallel asynchronous function optimization
 * Python as the native environment for evaluating functions
 * JSON for specifying configurations and storing results
 * [MongoDB](http://www.mongodb.org) for persistent storage and inter-process communication
 * a serial-mode search program that does not require mongo
 * standard plotting scripts for visualizing experiment progress
 * sample machine learning algorithms to optimize
 * several optimization strategies for high-dimensional (e.g. 10-D to 50-D) functions

