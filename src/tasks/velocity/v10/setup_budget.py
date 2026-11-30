"""Durable cumulative wall time. A crash never resets the two-hour allowance."""
import json
import time
from pathlib import Path
from .checkpoint import atomic_json


class SetupBudgetExhausted(RuntimeError):pass


class SetupBudget:
    def __init__(self,path,limit=7200,clock=time.time):
        self.path=Path(path);self.clock=clock;self.last_write=0
        self.row=json.loads(self.path.read_text()) if self.path.exists() else dict(limit_seconds=limit,consumed_seconds=0.,active_since=None)
        if self.row['limit_seconds']!=limit:raise ValueError('setup time allowance cannot change on resume')
        if self.row['active_since'] is not None:
            # Conservative recovery: unclosed active time is charged, never refunded.
            self.row['consumed_seconds']+=max(0,clock()-self.row['active_since'])
        self.started=clock();self.row['active_since']=self.started;self.save()

    @property
    def consumed(self):return self.row['consumed_seconds']+max(0,self.clock()-self.started)

    def save(self):
        atomic_json(self.path,self.row);self.last_write=self.clock()

    def check(self):
        if self.consumed>=self.row['limit_seconds']:raise SetupBudgetExhausted('cumulative setup stage reached 7200 seconds')

    def close(self):
        self.row.update(consumed_seconds=self.consumed,active_since=None);self.save()
