STALE OLD TUTORIAL - WILL DELETE SOON
=====================================

The tutorial will walk through:

* defining a function for `hyperopt` to optimize
* optimizing that function in serial mode with random search
* optimizing that function in serial mode with SMBO search
* optimizing that function in parallel using mongodb

N.B: THESE INSTRUCTIONS ARE STALE - [notes from Graham Taylor's co-op student](./GWTnotes) may help in making this work with the current trunk.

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

    class AvsB(hyperopt.Bandit):
        def __init__(self):
            hyperopt.Bandit.__init__(self,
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

Later steps of the tutorial  will assume that this code has been written to
a file called "ab.py" that resides in the python search path (PYTHONPATH).
Putting it in the current working directory is usually sufficient.

The next few paragraphs will walk through this code.


### Bandit walk-thru: the ht_dist2 import

The first interesting line is the `ht_dist2` import:

`from hyperopt.ht_dist2 import one_of, normal, rSON2`

The symbols here are for defining the configuration grammar.

* `one_of(a, b, c, ...)` - stochastically chooses one of the arguments (all
    arguments equally probable).
* `normal` - stochastically choose a scalar from the given Gaussian
* `rSON2(key0, val0, key1, val1, ...)` - construct an ordered dictionary with
    the given key-value pairs. The keys must be strings, the values can be
    JSON-encodable constants or other ht_dist2 random constructions.


### Bandit walk-thru: specifying a template with __init__()

The purpose of the Bandit.__init__ method is to install the template, which
describes the configuration space over which the optimization algorithm might
search.
It also serves to identify the sampling distribution used by random search.


    template=one_of(
        rSON2(
            'arm', 'A',
            'x', normal(mu=5, sigma=1)),
        rSON2(
            'arm', 'B',
            'y', lognormal(mu=2, sigma=2)
            )))

In this code we've defined a configuration that is one of two things: either a
dictionary with ['arm'] == 'A' or a dictionary with ['arm'] == 'B'. In the first
case (arm A) there's an 'x' dictionary element that is normally-distributed
about 5 with standard deviation 1.  In the second case (arm B) there is no 'x',
but there is a 'y' that is lognormally distributed with mean 3 and std. dev. 2
in the exponential domain.

Draws from this distribution might look like
`{'arm': 'A', 'x': 4.2}`
or
`{'arm': 'B', 'y': 2.6}`.
They will have keys 'arm', and either 'x' or 'y'.

The dictionaries can be nested - an rSON2 random dictionary constructor can
include values defined as other rSON2 constructions, which may include one\_of
and so on.

### Bandit walk-thru: Evaluating a configuration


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

First, you'll notice that the evaluate function is not a normal instance method.
This is done to facilitate distributed programming - there is no self argument
to evaluate, and you should be able to implement the evaluate method without
access to a self pointer. It is possible to use a normal method
(instancemethod) but not strictly necessary.

The argd parameter contains a configuration sampled from the `template`
configuration grammar.

The ctrl parameter is an object that supports communication with the
results database and through that, the optimization algorithm.

The function returns a dictionary (`rval`) which must be JSON-encodable.
The dictionary can contain anything, but there are some conventions:

* 'loss' - the 'loss' should store the scalar of the function to minimize
* 'status' - the 'status' should be 'ok' in normal, successful conditions.

If this function exits via an exception, the 'status' flag will be set by the
caller to 'fail'.  The status flag is 'new' between the time the function starts
and the time that evaluate starts.
The status flag is 'running' during the execution of evaluate().

The status flag is used by optimization algorithms to decide how the other
result fields of a job should be interpretted.  It's possible for particular
optimization algorithms to request more precise status information and exercise
more fine-grained control over jobs.

The control object (ctrl) has logging methods (debug, info, warn, error) and a
`checkpoint` method. The checkpoint method can optionally accept a results
dictionary (e.g. `rval`). Calling checkpoint will do different things depending
on how evaluate was called (e.g. with a mongo backend, in serial test mode) but
its purpose is (a) to update the results database with a partial result, and
(b) to inform the optimizer and experimenter that the job is still running.
In distributed settings, machines are rebooted from time to time, and jobs
crash; checkpointing every few minutes makes it possible to detect when a
process disappears without warning.

### Bandit walk-thru: optional things omitted from the example

There are also some optional things a `Bandit` subclass can define:

* `loss(result)` - an optional method for interpreting the result of evaluate() as a scalar
    By default this function returns the result['loss'] where result came from
    evaluate(...).
* `status(result)` - an optional method for interpreting the result of
    evaluate() as a status string.
    By default this function returns the result['status'] where result came from
    evaluate(...).
* `dryryn_argd()` - a specific configuration value to be used for testing this Bandit

The docstrings of these methods in hyperopt.base.Bandit explains each in more
technical detail.


Testing search with a SerialExperiment
--------------------------------------

Now that we have defined a Bandit, we can optimize it with one the built-in
Bandit-solving algorithms (subclasses of `hyperopt.BanditAlgo`).

For short-running evaluation functions such as the one in our example above,
there is no need for multi-process or multi-host parallelism.  We can run the
entire optimization in a single process and it will be reasonably quick. We can
launch this sort of search easily from the command-line. To evaluate this
function with random search, type:

    $ hyperopt-search ab.AvsB hyperopt.bandit_algos.Random

The second positional argument is the full Python symbol name of the
optimization algorithm.  So for another example, to evaluate this function with an adaptive search, type:

    $ hyperopt-search ab.AvsB hyperopt.bandit_algos.AdaptiveParzenGM

These commands assume that you wrote the tutorial code above (that defined AvsB)
in a file called "ab.py" that resides either in the Python search path
(PYTHONPATH) or in the current working directory.

The "hyperopt-search" command is in the "bin/" subdirectory of the hyperopt
github repo.

Stop the program by typing CTRL-C when you've run out of patience.
It will save its state to a file called "experiment.pkl" or whatever file you
specify with the "--save" option.

When you start the program, by default it will resume whatever experiment was
saved in the "experiment.pkl" file (or whatever file is named by the --load
option).

N.B. : This can be confusing - if you run a search command it might not use the
bandit and algorithm that you wrote, because it secretly loaded an old
experiment.pkl file.  What's a better interface for this? (Issue #1)


### Plotting the search results

XXX


### Analyzing search results with a custom program

To analyze search results with a custom Python program, load the experiment
history by unpickling the saved "experiment.pkl" file, which contains one object - a
SerialExperiment instance.  It has a `.trials` attribute which is a list of
configurations.  It also has a `.results` attribute which is a corresponding
list of result dictionaries.  Together, the trials and results contain the
history of the experiment.  There is also a `.bandit` attribute and a
`.bandit_algo` attribute, which are instances of the classes named on the
commandline.  Their internal attributes should be available for inspection as
well, see their documentation for details.


Testing search with a Parallel Mongo Experiment
-----------------------------------------------

To set up a parallel mongo search you have to do three steps:

 1. start a `mongod` instance
 1. start one or more `hyperopt-mongo-worker` processes
 1. start a `hyperopt-mongo-search` processes


### Starting mongo

For more information on how to start a mongod instance, see
[mongodb](http://www.mongodb.org) documentation.  For now there are no special
requirements on the setup of the database, except that passwords should not used.


### Starting worker processes

If mongodb was setup on the localhost at the default port, then starting the
mongo-worker process(es) is as easy as typing

    $ hyperopt-mongo-worker

To specify another host, port, or database you can use the more complete
command:

    $ hyperopt-mongo-worker --mongo=mongo://host:port/database

The workers should print out status lines periodically about how there are no
jobs to do, and they are going back to sleep for some number of seconds.  They
poll the database when they are not evaluating a configuration.

The hyperopt-mongo-worker command has options, which are described with the
"--help" option:

* "--help" - show help and exit
* "--mongo" - set which database to use
* "--poll-interval" - how often should the process poll the db
* "--workdir" - directory for worker processes to use
* "--max-jobs" - exit after evaluating this many configurations (default inf)
* "--max-consecutive-failures" - exit after this many evaluations raise exception


### Starting the search process

To initiate a search, run the mongo version of hyperopt-search:

    $ hyperopt-mongo-search ab.AvsB hyperopt.bandit_algos.AdaptiveParzenGM

This command will connect to the default mongo process (mongo://localhost:21017/hyperopt) and poll.
Whenever there are no unstarted jobs, it will present the current experiment
state to the given optimization algorithm, ask for a single new configuration
and insert it into the database.

The hyperopt-mongo-search command has options, which are described with the
"--help" option:

* "--help" - show help and exit
* "--mongo" - set which database to use
* "--clear-existing" - restart the search for the named bandit and algo
* "--exp-key" - label the jobs of this search process with this key (defaults to bandit/algo)
* "--poll-interval" - how often should the process poll the db
* "--steps" - stop the search after this many jobs (default inf)
* "--workdir" - default directory for worker processes to use


### Plotting the search results

The result of a completed or ongoing experiment can be visualized by typing:

    $ hyperopt-mongo-show --bandit=ab.AvsB --algo=hyperopt.bandit_algos.AdaptiveParzenGM

Use the names of the bandit and optimization algorithm that were passed to
`hyperopt-mongo-search`, and this program will print the time vs. loss summary
of the results in the database.


### Analyzing search results with a custom program using MongoJobs

The easiest way to access the state of a running or completed mongo experiment is to use the `hyperopt.mongoexp.MongoJobs` class.

XXX: Python example of creating one and looking up the experiment state


### Analyzing search results with a custom program using mongodb directly

If you want to access the results in the mongodb directly, then you can find them using the following schema.
Trials and results are stored in the mongo database in the following collections:

* jobs - documents of a standard form used to store suggested trials and their
  results.  These documents have keys:
    * spec : configuration returned by `bandit_algo.suggest`
    * exp\_key: an identifier of which driver suggested this trial
    * cmd: a tuple (protocol, ...) identifying bandit.evaluate
    * state: 0, 1, 2, 3 for job state (new, running, ok, fail)
    * owner: None for new jobs, (hostname, pid) for started jobs
    * book\_time: time a job was reserved
    * refresh\_time: last time the process running the job checked in
    * result: the subdocument returned by bandit.evaluate
    * error: for jobs of state 3, a reason for failure.
    * logs: a dict of sequences of strings received by ctrl object
      * info: info messages
      * warn: warning messages
      * error: error messages

* fs - a gridfs storage collection (used for pickling)

* config - a collection with a single document, telling workers in what folder
    to work. TODO: have a document per exp\_key instead.

* drivers - documents describing drivers. These are used to prevent two drivers
    from using the same exp_key simultaneously, and to attach saved states.

