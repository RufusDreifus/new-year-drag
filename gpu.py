"""One-device sign comparison. No external downloads, CPU fallback, or remote jobs."""
import argparse,ctypes as ct,datetime as dt,json,shutil,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
from geometry import prepare
from analyze import case,analyze,require

BASE=Path(__file__).resolve().parent
SHAPE=(384,384,224)
YEARS=(2026,2027)
def devices():
    u=ct.c_uint32; ptr=ct.c_void_p
    try:lib=ct.CDLL('libOpenCL.so.1')
    except OSError as err: raise RuntimeError('OpenCL loader libOpenCL.so.1 is missing.') from err
    lib.clGetPlatformIDs.argtypes=[u,ct.POINTER(ptr),ct.POINTER(u)]
    lib.clGetDeviceIDs.argtypes=[ptr,ct.c_uint64,u,ct.POINTER(ptr),ct.POINTER(u)]
    lib.clGetDeviceInfo.argtypes=[ptr,u,ct.c_size_t,ptr,ct.POINTER(ct.c_size_t)]
    n=u()
    rc=lib.clGetPlatformIDs(0,None,ct.byref(n))
    if rc==-1001 or (rc==0 and n.value==0):
        raise RuntimeError('No OpenCL platform detected. Check nvidia-smi and the NVIDIA OpenCL driver. No computation started.')
    require(rc==0,f'OpenCL platform enumeration failed ({rc})')
    platforms=(ptr*n.value)()
    require(lib.clGetPlatformIDs(n,platforms,None)==0,'OpenCL platforms unavailable')
    result=[]
    for p in platforms:
        count=u()
        rc=lib.clGetDeviceIDs(p,0xffffffff,0,None,ct.byref(count))
        if rc==-1:continue
        require(rc==0,'OpenCL device enumeration failed')
        ids=(ptr*count.value)()
        require(lib.clGetDeviceIDs(p,0xffffffff,count,ids,None)==0,'OpenCL devices unavailable')
        for d in ids:
            def info(code,number=False):
                buf=ct.c_uint64() if number else ct.create_string_buffer(4096)
                require(lib.clGetDeviceInfo(d,code,ct.sizeof(buf),ct.byref(buf),None)==0,'OpenCL device query failed')
                return buf.value if number else buf.value.decode(errors='replace').strip()
            result.append(dict(id=len(result),name=info(0x102b),vendor=info(0x102c),
                        driver=info(0x102d),gpu=info(0x1000,True)==4,bytes=info(0x101f,True)))
    return result

def choose(devs,index):
    for r in devs:
        print(f"OpenCL {r['id']}  {r['name']}  {'GPU' if r['gpu'] else 'non-GPU'}  {r['bytes']/2**30:.1f} GiB")
    g=[x for x in devs if x['gpu']]
    require(bool(g),'No GPU available in OpenCL. CPU execution is disabled.')
    if index is None:
        named=[x for x in g if 'quadro rtx 4000' in x['name'].lower()]
        if len(named)==1:return named[0]
        if len(g)==1:return g[0]
        raise ValueError('Multiple GPUs present. Run bash run.sh --device N using a listed GPU ID.')
    require(0<=index<len(devs) and devs[index]['gpu'],'Requested OpenCL ID is absent or not a GPU.')
    return devs[index]

def make_inputs(root,year,index,smoke=False):
    p=root/str(year)
    p.mkdir()
    m=prepare(p,year,SHAPE,80,300 if smoke else 54000,75,.06,'FluidX3D 3.9 GPU')
    m.update(device=index,burn_steps=0 if smoke else 18000,volume_first=75 if smoke else 42000,
             volume_stride=75,volume_shape_zyx=[80,140,126],display_dx_m=.025)
    (p/'meta.json').write_text(json.dumps(m,indent=2)+'\n')
    (p/'device_year.txt').write_text(f'{index} {year}\n')
    n=tuple(map(int,(p/'case.txt').read_text().split()[:3]))
    require(n==SHAPE and m['z_slice']==128 and m['x0']==216,'bad coordinates')
    mask=np.fromfile(p/'solid.u32','<u4'); ids=np.fromfile(p/'digit.u8','u1')
    require(np.bincount(ids).tolist()==[6400,7680,6400,7680 if year==2026 else 3840],'digit sizes')
    require(np.unique(mask).size==len(ids) and np.unique(mask//384).size*8==mask.size,'extrusion')
    require(abs(m['area_m2']-(.55 if year==2026 else .475))<1e-8,'area')
    print(f"{year}   {len(mask):,} solid cells   {m['area_m2']:.3f} m²   {m['steps']:,} steps")
    return p

def gpu_history(root,stats):
    a,b=[stats['cases'][y] for y in YEARS]
    delta=stats['drag_reduction_pct']
    change=f'{abs(delta):.1f}% '+('less' if delta>0 else 'more') if abs(delta)>=.05 else 'essentially the same'
    device=stats['settings']['actual_device']
    summary=(f"2026 versus 2027 at 100 km/h\n\n"
             f"GPU {device[1]}   {device[2]}   driver {device[4]}\n"
             "FluidX3D 3.9   D3Q19   SRT   FP16S   subgrid model\n"
             "384 × 384 × 224    33,030,144 cells    12.5 mm grid\n"
             "Average from 480 force samples after 18,000 steps through step 54,000.\n"
             "Samples at 0.488025–1.458000 s with 0.002025 s spacing.\n\n")
    for year in YEARS:
        s=stats['cases'][year]
        summary+=f"{year}   {s['mean_N']:.3f} N   CD {s['CD']:.5f}   {s['area_m2']:.3f} m²   {s['wall_s']:.1f} s wall time\n"
        summary+="  Forces from left to right in N    "+'   '.join(f'{v:.3f}' for v in s['digits_N'])+'\n'
    summary+=f"\n2027 has {change} drag compared with 2026.\n"
    summary+=f"2027 minus 2026    {b['mean_N']-a['mean_N']:+.3f} N\n"
    summary+=f"Change in the unchanged first three digits    {stats['unchanged_202_force_change_N']:+.3f} N\n"
    summary+='Reduction in each consecutive quarter    '+'   '.join(f'{v:.3f}%' for v in stats['block_reductions_pct'])+'\n'
    summary+='These blocks describe one correlated time history per sign. The calculation does not establish mesh independence.\n'
    (root/'GPU_summary.txt').write_text(summary)
    post=f"""Will 2027 be less of a drag?

I put 2026 and 2027 in a virtual wind tunnel at 100 km/h. Each lit segment of a metre-tall digital clock was a solid bar, with open air between the bars.

When the 6 becomes a 7, four bars disappear and one appears. That leaves 19 bars where there used to be 22.

The frontal area drops by 13.6%. What happens to the drag?

2026 → {a['mean_N']:.1f} N
2027 → {b['mean_N']:.1f} N

In this simulation, 2027 had {change} drag.

Look at the second 2 about seven seconds into the video. I never moved that digit. Its mean drag was {a['digits_N'][2]:.1f} N beside the 6 and {b['digits_N'][2]:.1f} N beside the 7.

I used FluidX3D by Dr. Moritz Lehmann on a {device[2]} with 33 million cells. This is a numerical experiment with one run per sign.

Happy New Year! 🥂

If I doubled the gap between the digits, would you expect the advantage to grow or shrink?

#CFD #FluidMechanics #HappyNewYear"""
    (root/'LinkedIn_draft.txt').write_text(post+'\n')
    print(summary)

def archive(root):
    file=root/'GPU_results.zip'
    tmp=root/'GPU_results.part.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for y in YEARS:
            folder=root/str(y)
            for name in ['meta.json','history.csv','case.txt','device_year.txt','elapsed_s.txt','gpu.txt','complete.txt','solid.u32','digit.u8','slice.f32']:
                z.write(folder/name,f'{y}/{name}')
        for name in ['summary.json','drag.csv','GPU_summary.txt','LinkedIn_draft.txt','GPU_comparison.png','GPU_comparison.mp4']:
            if (root/name).is_file():z.write(root/name,name)
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'results archive integrity')
    tmp.replace(file)
    print('Results archive',file,flush=True)

def finish(root,render):
    stats=analyze(root,True)
    gpu_history(root,stats)
    archive(root)
    if render:
        try:
            from movie import render as video
            video(root,stats)
            archive(root)
        except Exception as err:
            print('The numerical results are safe. Rendering failed:',err,file=sys.stderr)
            print('After correcting the rendering dependencies, run bash run.sh --render',root,file=sys.stderr)
            raise
    print('Completed batch',root)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',type=int,default=None,help='OpenCL GPU ID. Default is Quadro RTX 4000 or the only GPU.')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--prepare-only',action='store_true',help='validate the two meshes without an OpenCL device')
    actions.add_argument('--smoke',action='store_true',help='only a 300-step device check per sign')
    actions.add_argument('--list',action='store_true',help='show visible OpenCL devices')
    actions.add_argument('--render',type=Path,help='render a completed local batch without rerunning CFD')
    parser.add_argument('--no-video',action='store_true',help='compute and archive without rendering the clip')
    args=parser.parse_args()
    if args.render:
        root=args.render.resolve()
        if not (BASE/'wake.so').exists():subprocess.run(['bash','build.sh'],cwd=BASE,check=True)
        return finish(root,True)
    dev=None
    if not args.prepare_only:
        found=devices()
        if args.list:
            for d in found:print(d)
            return
        dev=choose(found,args.device)
        print(f"Using GPU {dev['id']}  {dev['name']}",flush=True)
        require(dev['bytes']>=np.prod(SHAPE)*67,'Device memory below main array size.')
        require(shutil.disk_usage(BASE).free>1_000_000_000,'Please allow at least 1 GB of free disk space.')
    prefix='inputs' if args.prepare_only else ('device_check' if args.smoke else 'pair')
    root=BASE/'runs'/(prefix+dt.datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
    root.mkdir(exist_ok=False,parents=True)
    print('Batch',root,flush=True)
    folders=[make_inputs(root,y,dev['id'] if dev else (args.device or 0),args.smoke) for y in YEARS]
    if args.prepare_only:
        print('Two masks checked. No GPU work requested.')
        return
    print('Building FluidX3D and the 3D wake renderer...',flush=True)
    subprocess.run(['bash','build.sh'],cwd=BASE,check=True)
    for folder in folders:
        print('Starting',folder.name,'on',dev['name'],flush=True)
        tic=time.perf_counter()
        subprocess.run([str(BASE/'bin'/'wind_gpu'),str(dev['id'])],cwd=folder,check=True)
        (folder/'elapsed_s.txt').write_text(f'{time.perf_counter()-tic:.3f}\n')
        check=(folder/'gpu.txt').read_text().splitlines()
        require(check[:2]==['GPU',str(dev['id'])],'device changed or unavailable')
        if args.smoke:
            require((folder/'complete.txt').read_text().strip()=='300','device check incomplete')
            require((folder/'vorticity.u8').stat().st_size==4*126*140*80,'device check volume missing')
            continue
        _,s=case(folder,True)
        print(f"Validated {folder.name}   {s['mean_N']:.2f} N   {s['wall_s']:.1f} seconds",flush=True)
    if args.smoke:
        print('Both GPU device tests passed. No production results were computed.')
        return
    finish(root,not args.no_video)
if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as err:
        sys.exit(f'Run stopped. {err}')
