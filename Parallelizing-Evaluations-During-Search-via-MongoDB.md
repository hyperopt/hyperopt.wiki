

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
