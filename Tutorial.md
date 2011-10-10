
`hyperopt` User Tutorial 
========================

The tutorial will walk through:

* defining a function for `hyperopt` to optimize
* optimizing that function in serial mode with random search
* optimizing that function in serial mode with SMBO search
* optimizing that function in parallel using mongodb


Defining an optimization problem
--------------------------------

The first step in using hyperopt to optimize a function is specify that
function.
We'll do this by subclassing `hyperopt.Bandit`.
There are two things required of a `Bandit` subclass:

1. `template` - a configuration grammar specification of the search domain
2. `evaluate` - a classmethod for evaluating a configuration

The template describes what kinds of configurations evaluate can work on,
and evaluate computes a *loss* associated with any given configuration.
The optimization algorithms in hyperopt manipulate this configuration to
minimize the loss.

For the tutorial we'll work with this example: 

    import time
    import hyperopt
    from hyperopt.ht_dist2 import one_of, normal, rSON2

    class Distractor(hyperopt.Bandit):
        def __init__(self):
            Base.__init__(self,
                template=one_of(
                    rSON2(
                        'arm', 'A',
                        'x', normal(mu=5, sigma=1)),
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

The next few paragraphs will walk through this code.
The first interesting line is the `ht_dist2` import:

`from hyperopt.ht_dist2 import one_of, normal, rSON2`

asdf

There are also some optional things a `Bandit` subclass can define:

1. `loss(result)` - an optional method for interpreting the result of evaluate() as a scalar
    By default this function returns the `result['loss']` where result came from
    `evaluate(...)`
2. `status(result)` - an optional method for interpreting the result of
    evaluate() as a status string.
    By default this function returns the `result['status']` where result came from
    `evaluate(...)`
3. `dryryn_argd()` - a specific configuration value to be used for testing this Bandit
