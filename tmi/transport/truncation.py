"""Explain page directory failures in classic TIFF, without patient-level output."""
import numpy as np
from pathlib import Path
import struct
import pandas as pd
from .pages import P,manifest
from .audit import write


def layout(path):
    with path.open('rb') as f:
        n=path.stat().st_size
        endian={b'II':'<',b'MM':'>'}.get(f.read(2))
        if not endian or struct.unpack(endian+'H',f.read(2))[0]!=42:
            return 'unrecognized',0
        seen=set()
        while f.tell()+4<=n:
            ptr=struct.unpack(endian+'I',f.read(4))[0]
            if ptr==0:
                return 'valid_end',len(seen)
            if ptr+2>n:
                return 'directory_beyond_end',len(seen)
            if ptr in seen:
                return 'cycle',len(seen)
            seen.add(ptr)
            f.seek(ptr)
            k=struct.unpack(endian+'H',f.read(2))[0]
            if k==0:
                return 'empty_directory',len(seen)-1
            f.seek(k*12,1)
        return 'incomplete_directory',len(seen)


def main():
    problems=[]
    for i,row in enumerate(manifest()):
        with np.load(P/'pixels'/f'{i}.npz') as d:
            for j in np.where((d['errors']>0)|(d['warnings']>0))[0]:
                status,count=layout(Path(row['oct_images'][str(j+1)]))
                got=int((d['site']==j).sum())
                problems.append(dict(status=status,stacks=1,decoded=got,directories=count))
    if problems:
        t=pd.DataFrame(problems).groupby('status').sum().reset_index()
        write(t,'file_integrity')
        print(t.to_string(index=False))


if __name__=='__main__':
    main()
