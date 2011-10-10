
`hyperopt` User Tutorial 
========================

The tutorial will walk through:

* defining a function for `hyperopt` to optimize
* optimizing that function in serial mode with random search
* optimizing that function in serial mode with SMBO search
* optimizing that function in parallel using mongodb


Defining an optimization problem
================================

The first step in using hyperopt to optimize a function is specify that
function.
We'll do this by subclassing `hyperopt.Bandit`.
There are three things required of a `Bandit` subclass:

1. template - a configuration grammar specification of the search domain
2. evaluate - a classmethod for evaluating a configuration
3. loss - a classmethod for interpreting the result of evaluate() as a scalar

The idea is to set these three things up so that the optimization algorithm can
adjust the strategy for generating configurations from the template, in
order to find a configuration with the lowest loss.

Here's our example: 

    import time
    import hyperopt
    from hyperopt.ht_dist2 import one_of, normal, rSON2

    class Distractor(hyperopt.Bandit):
        def __init__(self):
            Base.__init__(self,
                one_of(
                    rSON2(
                        'arm', 'A',),
                        'x', normal(mu=5, sigma=1)
                    rSON2(
                        'arm', 'B',
                        'y', normal(mu=3, sigma=2)
                        )))

        @classmethod
        def evaluate(cls, argd, ctrl):
            rval = {'start_time': time.time()}
            if argd['arm'] == 'A':
                rval['loss'] = max(0, argd['x'])
            else:
                rval['loss'] = max(1, argd['y'])
            rval['end_time'] = time.time()
            rval['status'] = 'ok'
            ctrl.info('done')
            return rval



