# Defining a Search Domain

Hyperopt's main job is to find the best value of a scalar-valued stochastic function over a set of possible inputs to that function.

The `hyperopt.fmin.Domain` class encapsulates
* the function being minimized
* the space over which to search

The tutorial will walk through how to write functions and search spaces.


## Defining a function to minimize

Hyperopt provides a few levels of increasing flexibility / complexity when it
comes to specifying functions to minimize.  The questions to think about as a
designer are
* do you want to save additional information beyond the function return value?
* do you want to use optimization algorithms that require more than the function
  value?
* do you want to communicate with other processes? (e.g. other workers, or the
  minimization algorithm)


### Simple functions that return scalars

In some cases (like the one here, repeated from the Features page) you may
feel you should be able to just find the optimal input to a Python function
that returns a Python float.
This kind of function is easy to write an intuitive.


```python
   from hyperopt import fmin, tpe, hp
   fmin(fn=lambda x, y: x ** 2 + y ** 2,
        space=[
            hp.uniform('a', -3, 3),
            hp.normal('b', 1, 1)],
        algo=tpe.suggest,
        max_evals=100)
```

### Functions that return dictionaries.

In some cases, you may well want to attach auxiliary information about what happened while your function evaluated a given point.
In other cases, you may *need* to attach auxiliary information so that it can
be retrieved by the optimization algorithm, or by other worker processes
evaluating other points.
In such cases, you can write your function to return a dictionary instead of a
float.

There are a few mandatory keys to that dictionary:
* 'status' - one of the keys from `hyperopt.STATUS_STRINGS`, such as 'ok' for
  successful completion, and 'fail' in cases where the function turned out to
  be undefined.
* 'loss' - the float-valued function value that you are trying to minimize, if
  the status is 'ok' then this has to be present.

There are some special optional keys too:

* 'attachments' -  a dictionary of key-value pairs whose keys are short
  strings (like filenames) and whose values are potentially long strings (like
  file contents) that should not be loaded from a database every time we
  access the record. (Also, MongoDB limits the length of normal key-value
  pairs so once your value is in the megabytes, you may *have* to make it an
  attachment.)

Since dictionary is meant to go with a variety of back-end storage
mechanisms, you should make sure that it is JSON-compatible.  As long as it's
a tree-structured graph of dictionaries, lists, tuples, numbers, strings, and
date-times, you'll be fine.

(HINT: To store numpy arrays, serialize them to a string, and consider storing
them as attachments.)

So for example, to write the function above in dictionary-returning style, it
would look like this:

```python
   import hyperopt
   from hyperopt import fmin, tpe, hp

   def fn(x, y):
       return {
           'loss': x ** 2 + y ** 2,
           'status': hyperopt.STATUS_OK,
       }

   fmin(fn, space=[hp.uniform('a', -3, 3), hp.normal('b', 1, 1)],
        algo=tpe.suggest, max_evals=100)
```


### Functions that require IPC and runtime logging

For full control (WRITEME)

* Use the `fmin_pass_expr_memo_ctrl` decorator
* call `pyll.rec_eval` in your own function to build the search space point
  from `expr` and `memo`.
* use `ctrl`, an instance of `hyperopt.Ctrl` to communicate with the live
  trials object.


## Defining a search space

WRITEME

### Searching document spaces

You can nest optimizable nodes within lists, dictionaries, tuples.

You can use such nodes as arguments to pyll functions (see pyll).

WRITEME


### Optimizable nodes

* choice
* randint

* uniform
* quniform
* loguniform
* qloguniform

* normal
* qnormal
* lognormal
* qlognormal


# Extra stuff for Srini (for now!)

```
import hyperopt
from hyperopt import fmin, tpe, hp

from hyperopt import Trials
from hyperopt.mongoexp import MongoTrials

trials = Trials()

trials2 = MongoTrials('mongo://localhost:1234/my_db')

def fn(x, y):
     return {
         'loss': x ** 2 + y ** 2,
         'status': hyperopt.STATUS_OK,
     }

fmin(fn,
    space=[hp.uniform('a', -3, 3), hp.normal('b', 1, 1)],
    algo=tpe.suggest,
    max_evals=100,
    #trials=trials,  # -- runs locally, synchronously
    trials=trials2,  # -- runs async
    )

print trials
```
