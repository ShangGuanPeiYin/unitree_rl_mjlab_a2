import torch

from src.tasks.velocity.p3.active import ActiveFeet
from src.tasks.velocity.p3.course import DEFAULT, load_course
from src.tasks.velocity.p3.gait import FootTransfers
from src.tasks.velocity.p3.train import reverse_guard

CFG = load_course(DEFAULT.with_name('height_gait.json'))


def test_course_and_reverse_guard():
    stages = CFG['stages']
    assert [s['rise'] for s in stages] == [i/100 for i in range(4,21,2)] + [.2,.2]
    assert all(s['levels']==[5,10,20] for s in stages)
    assert sum(s['rounds'] for s in stages)==6500
    state = {}
    row = dict(episodes=100, success=94, rmse=.07)
    report = dict(tasks=dict(reverse=row))
    assert not reverse_guard(report,state)
    row.update(success=99,rmse=.081)
    assert not reverse_guard(report,state) and state['bad_reverse']==2
    row.update(rmse=.08)
    assert reverse_guard(report,state) and state['bad_reverse']==0


def test_sticky_drag_incremental_lift_and_reset():
    a = ActiveFeet(2,'cpu')
    g = FootTransfers(2,'cpu')
    load = torch.ones(2,4,dtype=torch.bool)
    feet = torch.zeros(2,4,3)
    feet[:,:,2] = .232
    h = torch.full((2,4),.2)
    levels = torch.full((2,),5)
    zone = torch.tensor([True,False])
    speed = torch.zeros_like(h)

    def advance():
        out = a.advance(g,feet,load,load,h,zone,zone,speed,levels)
        old = g.depth
        g.step(feet,load,load,h,levels,.04)
        a.landed(g.depth>old)
        return out[:3]

    speed.fill_(.3)
    assert advance()[1].tolist()==[0.,1.]
    speed.zero_()
    for _ in range(45):
        _,gate,cost = advance()
    assert gate.tolist()==[0.,1.] and cost[0]>4 and cost[1]==0
    total = 0.
    for _ in range(4):
        load[:,0] = False
        feet[:,0,2] += .025
        for _ in range(5):
            total += float(advance()[0][0])
        load[:,0] = True
        feet[:,0,2] -= .025
        for _ in range(4):
            advance()
    assert abs(total-.12)<1e-5
    assert a.counts[0,0]==4 and g.count.sum()==0
    assert abs(a.heights[0,0]-.1)<1e-5
    a.reset([0])
    assert all(not t[0].any() for t in vars(a).values())


def test_unsafe_reasons_can_overlap():
    a = ActiveFeet(2,'cpu')
    flags = a.report([0,1],torch.tensor([[3,0,3,10,9,5],[0,3,2,11,10,0]]))['unsafe_flags']
    assert flags.tolist()==[[True,False,True,False,False],[False,True,False,True,True]]
