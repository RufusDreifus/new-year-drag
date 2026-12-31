"""Audit each case before comparing mean forces. Python + NumPy only."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from geometry import bars

def require(test,why):
    if not test: raise ValueError(why)

def case(folder,check_fields=False):
    folder=Path(folder)
    m=json.loads((folder/'meta.json').read_text())
    Y=m['year']; H=m['H']
    require(Y in (2026,2027) and m['solver']=='FluidX3D 3.9 GPU','unexpected solver or sign')
    require(m['steps']==54000 and m['burn_steps']==18000 and m['stride']==75,'not a production run')
    gpu=(folder/'gpu.txt').read_text().splitlines()
    require(len(gpu)==6 and gpu[0]=='GPU' and int(gpu[1])==m['device'],'OpenCL GPU identity')
    m['actual_device']=gpu
    nx,ny,nz=m['shape']
    n=m['solid_cells']
    require((folder/'complete.txt').read_text().strip()==str(m['steps']),f'{Y} incomplete')
    mask=np.fromfile(folder/'solid.u32','<u4')
    require(mask.size==n and len(np.unique(mask))==n and mask.max()<nx*ny*nz,'solid mask')
    area=np.unique(mask//nx).size*m['dx_m']**2
    require(abs(m['area_m2']-area)<1e-8 and abs(area-.025*len(bars(Y)))<1e-8,'projected area')
    require(abs(n*m['dx_m']**3-area*.1)<1e-8,'solid volume')
    require(abs(H*m['dx_m']-1)<1e-9 and 0<m['ul']<.12,'cell size or lattice speed')
    require(abs(m['dt_s']-m['ul']/(H*m['U_ms']))<1e-11,'time mapping')
    hist=np.genfromtxt(folder/'history.csv',delimiter=',',names=True)
    require(np.array_equal(hist['step'],np.arange(m['stride'],m['steps']+1,m['stride'])),'time samples')
    require(all(np.isfinite(hist[key]).all() for key in hist.dtype.names),'non-finite data')
    require(np.allclose(hist['t_s'],hist['step']*m['dt_s'],rtol=2e-5,atol=1e-8),'SI time')
    peak=hist['peak_abs_ux_over_U']
    density=hist['mean_rho_slice']
    require(peak.max()<5 and density.min()>.7 and density.max()<1.3,'stability')
    if check_fields:
        require((folder/'slice.f32').stat().st_size==nx*ny*4,'slice file')
        require((folder/'vorticity.u8').stat().st_size==161*126*140*80,'vorticity file')
        require((folder/'final_uvw.f32').stat().st_size==126*140*80*12,'final velocities')
        require(np.isfinite(np.fromfile(folder/'final_uvw.f32','<f4')).all(),'invalid final velocity')
        require(np.isfinite(np.fromfile(folder/'slice.f32','<f4')).all(),'invalid final slice')
        v=np.memmap(folder/'vorticity.u8',dtype='u1',mode='r',shape=(161,126*140*80))
        require(np.all(v.max(axis=1)>0),'blank wake field')
    burn=m.get('burn_steps',m['steps']//2)
    require(burn%m['stride']==0,'partial averaging interval')
    use=hist[hist['step']>burn]
    require(len(use)%4==0 and len(use)>=8,'block length')
    force=use['drag_N']
    mean=force.mean()
    require(mean>0,'nonpositive mean drag')
    q=.5*m['rho_kg_m3']*m['U_ms']**2
    stats=dict(year=Y,bars=len(bars(Y)),area_m2=area,blockage_pct=100.*area/(ny*nz*m['dx_m']**2),
               mean_N=mean,CD=mean/(q*area),start_s=burn*m['dt_s'],end_s=m['dt_s']*m['steps'],
               samples=len(force),blocks_N=[float(z.mean()) for z in np.split(force,4)],
               peak_speed_ratio=float(peak.max()),mean_density_range=[float(density.min()),float(density.max())])
    if 'digit1_N' in use.dtype.names:
        digits=np.column_stack([use[f'digit{i}_N'] for i in range(1,5)])
        require(np.allclose(digits.sum(axis=1),force,rtol=1e-7),'per-digit force closure')
        require((digits.mean(axis=0)>0).all(),'missing force on one or more digits')
        stats['digits_N']=digits.mean(axis=0).tolist()
        stats['wall_s']=float((folder/'elapsed_s.txt').read_text())
        stats['prefix_blocks_N']=[float(z.mean()) for z in np.split(digits[:,:3].sum(1),4)]
    require("digits_N" in stats,"Missing digit loads")
    return m,stats

def analyze(root,check_fields=False,write=True):
    root=Path(root)
    folders=[root/'2026',root/'2027']
    results={}
    keys=['shape','dx_m','steps','stride','solver','ul','rho_kg_m3','nu_m2_s','U_ms','dt_s','x0','y0','z0','z_slice','burn_steps','device','actual_device']
    ref=None
    for p in folders:
        m,s=case(p,check_fields)
        require(int(p.name)==m['year'],'year mismatch')
        params={k:m.get(k) for k in keys}
        if ref is not None: require(ref==params,'incompatible cases')
        ref=params
        results[m['year']]=s
    a,b=results[2026],results[2027]
    factor=b['area_m2']/a['area_m2']
    ratio=b['mean_N']/a['mean_N']
    summary=dict(settings=ref,cases=results,
        area_reduction_pct=100*(1-factor),drag_reduction_pct=100*(1-ratio),
        drag_saved_N=a['mean_N']-b['mean_N'],CD_change_pct=100*(ratio/factor-1),
        equal_CD_prediction_N=a['mean_N']*factor,
        block_reductions_pct=(100*(1-np.array(b['blocks_N'])/np.array(a['blocks_N']))).tolist())
    if 'digits_N' in a:
        summary['unchanged_202_force_change_N']=sum(b['digits_N'][:3])-sum(a['digits_N'][:3])
        summary['unchanged_202_block_changes_N']=(np.array(b['prefix_blocks_N'])-np.array(a['prefix_blocks_N'])).tolist()
    ranked=sorted(results.values(),key=lambda d:d['mean_N'])
    if write:
        (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        with (root/'drag.csv').open('w',newline='') as fh:
            fields=['year','bars','area_m2','mean_N','CD','blockage_pct','start_s','end_s','samples']
            w=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore')
            w.writeheader();w.writerows(ranked)
    for r in ranked:
        print(f"{r['year']}   {r['bars']} bars   {r['area_m2']:.3f} m²   {r['mean_N']:.3f} N   CD {r['CD']:.4f}")
    print('2027 vs 2026, positive means less drag')
    print(f"Area reduction {100*(1-factor):.3f}%   Mean drag reduction {100*(1-ratio):.3f}%   CD change {100*(ratio/factor-1):+.3f}%")
    print("Four consecutive blocks (%)",np.round(summary['block_reductions_pct'],3))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--check-slices',action='store_true')
    p.add_argument('--read-only',action='store_true')
    a=p.parse_args()
    analyze(a.folder,a.check_slices,not a.read_only)
