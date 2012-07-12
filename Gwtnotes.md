James, here are my notes on getting hyperopt to run. I am not sure if
you want to pass them to that guy asking about hyperopt?
I have a bunch of references to 'Eric' who was the co-op using the package.

Hyperopt setup notes
================
It seems like hyperopt documentation has really diverged from what is
in the repository.

Here are some notes for getting it working.

    git clone --recursive git://github.com/jaberg/hyperopt.git

This avoids one from having to:
git submodule update --init

The demo, ab.py also has to be significantly changed:

    import time
    import hyperopt
    from pyll import scope

    class AvsB(hyperopt.Bandit):
      def __init__(self):
        hyperopt.Bandit.__init__(self,
            template=scope.one_of(
                dict(arm='A',
                     x=scope.normal(mu=5, sigma=1)
                     ),
                dict(arm='B',
                     y=scope.normal(mu=3, sigma=2)
                     )
                ))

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



In summary, hyperopt.ht_dist2 has been replaced by pyll.scope.
But one cannot do 'import pyll.scope' (because scope is not a
submodule).

So we do: 'from pyll import scope'. Then refer explicitly to:
scope.normal, scope.one_of, etc.

rSON2 is also gone. Just pass a dictionary instead, but Eric figured
out that you have to use the dict(a='b',c='d') syntax instead of
{'a':'b', 'c':'d'} otherwise it raises an error with SONify.



Note also that binary: hyperopt-search (serial) does not run since
hyperopt.experiments no longer exists.

We therefore just try to get hyperopt-mongo-search working.
Eric also discovered that hyperopt.bandit_algos.AdaptiveParzenGM will
not work since bandit_algos is gone. Therefore we're using
hyperopt.tpe.TreeParzenEstimator.

Now to run the demo, both the workers and the search need to have the
location of the launch script (i.e. ab.py) in their PYTHONPATH.
Note that we've put ab.py in $HOME/hyperopt-test.

So on master:
PYTHONPATH=$HOME/hyperopt-test hyperopt-mongo-search ab.AvsB
hyperopt.tpe.TreeParzenEstimator
On worker:
PYTHONPATH=$HOME/hyperopt-test hyperopt-mongo-worker
--mongo=mongo://192.168.1.1:27017/hyperopt

Right now, the version of pyll linked as a submodule to hyperopt
works.
Updating pyll also still seems to work.
Regardless of the pyll version, tests in pyll all pass, but some
hyperopt tests fail.
