"""Freeze exactly the two Relax training prefixes. No test files or models are loaded."""
from pathlib import Path
import os, hashlib, json, sys
import pyarrow as pa
import pyarrow.parquet as pq
from protocol import ROOT, write
os.chdir(ROOT)
os.umask(0o077)

def digest(file):
    with file.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def batches(path):
    n=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50,use_threads=False):
        assert batch.num_rows==50
        yield batch
        n+=batch.num_rows
        if n==5000:break
    assert n==5000
def main():
    training=Path(os.environ['DEEPEYES_PARQUETS'])/'tools'
    cache=ROOT/'recipe-data'
    cache.mkdir()
    for r in json.load(open('evidence/recipe-data.json'))['files']:
        name=r['source']
        src=training/name
        dst=cache/name
        assert digest(src)==r['original_sha256']
        if not dst.exists():
            temp=cache/(name+f'.{os.getpid()}.staging')
            with pq.ParquetWriter(temp,pq.ParquetFile(src).schema_arrow,compression='zstd',compression_level=1,
                                  write_statistics=False,use_compliant_nested_type=False) as sink:
                for b in batches(src):sink.write_batch(b,row_group_size=50)
        else:temp=dst
        packaged=pq.ParquetFile(temp)
        assert packaged.metadata.num_rows==5000
        n=0
        for a,b in zip(batches(src),batches(temp),strict=True):
            assert a.equals(b), (name,n)
            n+=a.num_rows
        assert n==5000
        if temp!=dst:
            os.link(temp,dst)
            temp.unlink()
        print('PASS',dst.relative_to(ROOT),n,'rows, all columns equal',dst.stat().st_size,flush=True)
        assert digest(dst)==r['sha256']
if __name__=='__main__':main()
