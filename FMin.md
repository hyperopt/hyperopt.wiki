
Hyperopt's job is to find the best value of a scalar-valued, possibly-stochastic function over a set of possible arguments to that function.
Whereas many optimization packages will assume that these inputs are drawn from a vector space,
Hyperopt is different in that it encourages you to describe your search space in more detail.
By providing more information about where your function is defined, and where you think the best values are, you allow algorithms in hyperopt to search more efficiently.

The way to use hyperopt is to describe:

* the objective function to minimize
* the space over which to search
* the database in which to store all the point evaluations of the search
* the search algorithm to use

This (most basic) tutorial will walk through how to write functions and search spaces,
using the default `Trials` database, and the dummy `random` search algorithm.
Section (1) is about the different calling conventions for communication between an objective function and hyperopt.
Section (2) is about describing search spaces.

Parallel search is possible when replacing the `Trials` database with
a `MongoTrials` one;
there is another wiki page on the subject of [using mongodb for parallel search](wiki/Parallelizing-Evaluations-During-Search-via-MongoDB).

Choosing the search algorithm is as simple as passing `algo=hyperopt.tpe.suggest` instead of `algo=hyperopt.random.suggest`.
The search algorithms are actually callable objects, whose constructors
accept configuration arguments, but that's about all there is to say about the
mechanics of choosing a search algorithm.

## 1. Defining a Function to Minimize

Hyperopt provides a few levels of increasing flexibility / complexity when it comes to specifying an objective function to minimize.
The questions to think about as a designer are
* Do you want to save additional information beyond the function return value, such as other statistics and diagnostic information collected during the computation of the objective?
* Do you want to use optimization algorithms that require more than the function value?
* Do you want to communicate between parallel processes? (e.g. other workers, or the minimization algorithm)

The next few sections will look at various ways of implementing an objective
function that minimizes a quadratic objective function over a single variable.
In each section, we will be searching over a bounded range from -10 to +10,
which we can describe with a *search space*:
```
space = hp.uniform('x', -10, 10)
```

Below, Section 2, covers how to specify search spaces that are more complicated.

### Simple functions that return scalars

The simplest protocol for communication between hyperopt's optimization
algorithms and your objective function, is that your objective function
receives a valid point from the search space, and returns the floating-point
*loss* (aka negative utility) associated with that point.


```python
   from hyperopt import fmin, tpe, hp
   fmin(fn=lambda x: x ** 2,
        space=hp.uniform('x', -10, 10),
        algo=tpe.suggest,
        max_evals=100)
```

This protocol has the advantage of being extremely readable and quick to
type.
One disadvantage of this protocol is that you cannot attach extra information
about each function evaluation.
In more involved objective functions, you might compute some other statistics
and diagnostics that you would like to save alongside the loss value for
analysis.

if your objective function is more
involved, and computes some diagnostic information that you would like to save
alongside the cost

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


## 2. Defining a Search Space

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

