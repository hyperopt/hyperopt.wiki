Hyperopt is designed to support different kinds of trial databases.  The default trial database (`Trials`) is based on Python lists and dictionaries, and does not support the asynchronous updates required for the parallel evaluation of trials. However, hyperopt also comes with a `MongoTrials` trials implementation that does support asynchronous updates, and the parallel evaluation of trials.

# Parallel `fmin()` with `MongoTrials`

WRITEME