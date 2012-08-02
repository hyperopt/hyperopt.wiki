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

The library provides a simple language (pyll) for expressing probabilistic grammars
over configurations. That language is generic, so that the optimization
algorithms
can operate on a range of configuration problems.

The one-slide version of how to use hyperopt:

   from hyperopt import fmin, tpe, hp
   fmin(fn=lambda x, y: x ** 2 + y ** 2,
        space=[
            hp.uniform('a', -3, 3),
            hp.normal('b', 1, 1)],
        algo=tpe.suggest,
        max_evals=100)

This will optimize the function over the given space using the TPE algorithm (`tpe`).

You use `hp.<...>` routines to construct a pyll program that defines the search space by showing
how to draw random samples from that space. The optimization algorithms work by inspecting the pyll program
and playing with the probability distributions you specified up front.

Parallel Search
---------------

To run fmin in parallel using multiple computers use a `trials` object that supports asynchronous updates, such as MongoTrials. To use MongoTrials, you have to first start a mongo database

   mongod --dbpath=. --port=12345 --nohttpinterface

And then run an importable Python script containing

   from hyperopt import fmin, tpe, hp
   from hyperopt.mongoexp import MongoTrials
   trials = MongoTrials('mongo://localhost:12345/dbname/jobs')
   def fn(x, y):
       return x ** 2 + y ** 2
   fmin(fn,
        space=[
            hp.uniform('a', -3, 3),
            hp.normal('b', 1, 1)],
        algo=tpe.suggest,
        trials=trials,
        max_evals=100)

This program will hang until you start up some *worker processes* that will evaluate the trial points.  At the shell, run `hyperopt-mongo-worker --mongo=localhost:12345/dbname` to start a worker process. It poll the mongo db for jobs, and insert the results. When jobs stop appearing in the db, it will quit shortly after.

The process running `fmin` will insert jobs into a mongo database, and the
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
