"""Deterministic paired assignment, blind to answer labels. Keep the four rotations together."""
import collections,json
from protocol import dataset,write,ROOT
workers = [
 ("pcl-a","a0","0,1",0,24000),("pcl-a","a1","2,3",2,24200),
 ("pcl-a","a2","4,5",4,24400),("pcl-a","a3","6,7",6,24600),
 ("pcl-b","b0","0,1",2,25000),("pcl-b","b1","2,3",4,25200),
 ("pcl-c","c0","0,1",1,24400)]
if __name__=='__main__':
    p={lane:dict(host=h,mask=m,first_physical=i,port=port,ids=[],judge_lane=k%2)
       for k,(h,lane,m,i,port) in enumerate(workers)}
    for item in dataset():
        offset={'vstar':0,'hr4':2,'hr8':5}[item['dataset']]
        i=(item['group']+offset)%len(p)
        rec=p[workers[i][1]]
        for mode in ('direct','tools'):
            rec['ids'].append(item['id']+'-'+mode)
    ids=[i for x in p.values() for i in x['ids']]
    assert len(ids)==len(set(ids))==3582
    print({k:len(x['ids']) for k,x in p.items()})
    write(ROOT/'configs/shards.json',p)
