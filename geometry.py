"""Exact rectangular masks for the two GPU cases."""
from pathlib import Path
import numpy as np
import json
SEGMENTS=dict(zip("0123456789",("abcdef","bc","abged","abgcd","fgbc","afgcd","afgecd","abc","abcdefg","abcdfg")))
# (y,z,width,height) in units of 50 mm. The observer is upstream at +x.
RECT={'a':(2,18,5,2),'b':(7,12,2,5),'c':(7,3,2,5),'d':(2,0,5,2),
      'e':(0,3,2,5),'f':(0,12,2,5),'g':(2,9,5,2)}

def bars(year):
    if int(year) not in (2026,2027): raise ValueError('Only 2026 and 2027 are supported.')
    return [(i,s,12*i+y,z,w,h) for i,d in enumerate(str(year))
            for s in SEGMENTS[d] for y,z,w,h in [RECT[s]]]

def prepare(path,year,shape,H,steps,stride,ul,solver):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    nx,ny,nz=shape
    assert H%20==0 and steps%stride==0
    k=H//20; dx=1/H
    x0=nx-2*H-2*k   # two clear heights upstream
    y0=(ny-45*k)//2; z0=(nz-20*k)//2
    assert min(x0,y0,z0)>2
    masks=[]; digit=[]; boxes=[]
    for i,seg,y,z,w,h in bars(year):
        X,Y,Z=x0,y0+k*y,z0+k*z
        zv,yv,xv=np.mgrid[Z:Z+h*k,Y:Y+w*k,X:X+2*k]
        masks.append(((zv*ny+yv)*nx+xv).astype('<u4').ravel())
        digit.extend([i]*xv.size)
        boxes.append([X,Y,Z,2*k,w*k,h*k])
    mask=np.concatenate(masks)
    assert np.unique(mask).size==mask.size
    area=mask.size/(2*k)*dx**2
    assert abs(area-len(boxes)*.025)<1e-8
    mask.tofile(path/'solid.u32')
    np.asarray(digit,dtype='u1').tofile(path/'digit.u8')
    mid=z0+14*k # upper strokes
    (path/'case.txt').write_text(' '.join(map(str,(*shape,dx,steps,stride,mid,mask.size)))+'\n')
    meta=dict(year=year,shape=shape,dx_m=dx,steps=steps,stride=stride,z_slice=mid,
              x0=x0,y0=y0,z0=z0,boxes_xyzwhd=boxes,area_m2=area,solid_cells=int(mask.size),
              blockage=area/(ny*nz*dx*dx),U_ms=100/3.6,ul=ul,rho_kg_m3=1.34,
              nu_m2_s=1.25e-5,solver=solver,H=H,dt_s=ul*dx/(100/3.6))
    (path/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta
