// New Year sign wind tunnel. Altered FluidX3D 3.9 setup, based on Dr. Moritz
// Lehmann's FluidX3D and the Santa wind tunnel. See LICENSE.md. The LBM kernels
// are unchanged. Only two stationary signs, selected OpenCL GPUs only.
#include "setup.hpp"
#include <fstream>
#include <iomanip>
#include <array>
#include <cstdint>
#include <cmath>

struct Vec {float x,y,z;};
extern "C" void curlmag(const Vec*, float*, int,int,int,float,float);
static_assert(sizeof(Vec)==3*sizeof(float), "packed vectors required");

static void insist(bool ok,const char* why){
    if(!ok){std::cerr<<"\nGPU sign test stopped. "<<why<<std::endl; std::exit(2);}
}
static const uchar tag[4]={TYPE_S, TYPE_S|TYPE_X, TYPE_S|TYPE_Y, TYPE_S|TYPE_X|TYPE_Y};
static constexpr uint SX=384u,SY=384u,SZ=224u;
static constexpr uint VX=126u,VY=140u,VZ=80u;
static constexpr uint XL=4u,YL=52u,ZL=32u;
static constexpr float Usi=100.0f/3.6f, ul=0.06f;
static constexpr ulong slab=ulong(SX)*SY, Ncell=slab*SZ, nvox=ulong(VX)*VY*VZ;

static void save_volume(LBM& lbm, std::ofstream& frames,bool final_frame) {
    // Read the three SoA velocity components only for the required Z slab.
    auto& d=*lbm.lbm_domain[0];
    for(uint q=0;q<3;q++)
        d.u.read_from_device(q*Ncell+ZL*slab,2ul*VZ*slab);
    std::vector<Vec> field(nvox);
    std::vector<float> mag(nvox);
    std::vector<unsigned char> packed(nvox);
    int bad=0;
    #pragma omp parallel for reduction(+:bad) schedule(static)
    for(int z=0;z<(int)VZ;z++)for(uint y=0;y<VY;y++)for(uint x=0;x<VX;x++){
        Vec v{0.f,0.f,0.f};
        const ulong i=(XL+2*x)+SX*((YL+2*y)+SY*(ZL+2*z));
        for(uint a=0;a<2;a++)for(uint b=0;b<2;b++)for(uint c=0;c<2;c++){
            const ulong j=i+a+SX*b+slab*c;
            if(lbm.flags[j]&TYPE_S)continue;
            const float vx=lbm.u.x[j],vy=lbm.u.y[j],vz=lbm.u.z[j];
            if(!(vx*vx+vy*vy+vz*vz<25.f*ul*ul))bad++;
            v.x+=vx; v.y+=vy; v.z+=vz;
        }
        const float k=1.f/(8.f*ul);
        field[x+VX*(y+VY*z)]={v.x*k,v.y*k,v.z*k};
    }
    insist(!bad,"Out-of-range or nonfinite velocity in wake crop.");
    curlmag(field.data(),mag.data(),VX,VY,VZ,Usi,.025f);
    #pragma omp parallel for schedule(static)
    for(int j=0;j<int(nvox);j++){
        packed[j]=(unsigned char)(std::min(mag[j]*(255.f/500.f),255.f)+.5f);
    }
    frames.write((char*)packed.data(),packed.size());
    insist(frames.good(),"Unable to write the wake. Check free disk space.");
    if(final_frame){
        std::ofstream out("final_uvw.f32",std::ios::binary);
        out.write((char*)field.data(),sizeof(Vec)*field.size());
        out.close();insist(out.good(),"Unable to write final velocities.");
    }
}

void main_setup(){
    uint nx,ny,nz,steps,stride,zp,count,requested,year;
    float dx;
    std::ifstream input("case.txt"), settings("device_year.txt");
    insist(bool(input>>nx>>ny>>nz>>dx>>steps>>stride>>zp>>count),"Invalid case.txt");
    insist(bool(settings>>requested>>year),"Invalid device_year.txt");
    insist(nx==SX&&ny==SY&&nz==SZ&&std::abs(dx-0.0125f)<1.e-7f&&zp==128u&&stride==75u,"Unexpected domain or sampling");
    insist((steps==54000u||steps==300u)&&((year==2026u&&count==28160u)||(year==2027u&&count==24320u)),"Unexpected case");
    constexpr float density=1.34f,visc=1.25e-5f;
    units.set_m_kg_s(1.0f,ul,1.0f,dx,Usi,density);
    LBM lbm(nx,ny,nz,units.nu(visc));
    insist(lbm.get_Nx()==nx&&lbm.get_Ny()==ny&&lbm.get_Nz()==nz,"Unexpected grid size.");
    auto& d=*lbm.lbm_domain[0];
    const auto& dev=d.get_device().info;
    insist(dev.is_gpu&&dev.id==requested,"Selected device is not the requested OpenCL GPU.");
    {
        std::ofstream report("gpu.txt");
        report<<"GPU\n"<<dev.id<<"\n"<<dev.name<<"\n"<<dev.vendor<<"\n"<<dev.driver_version<<"\n"<<dev.memory<<"\n";
        insist(report.good(),"GPU record unavailable.");
    }
    parallel_for(lbm.get_N(),[&](ulong n){
        uint x,y,z;lbm.coordinates(n,x,y,z);
        lbm.u.x[n]=-ul;
        if(!x||!y||!z||x+1==nx||y+1==ny||z+1==nz)lbm.flags[n]=TYPE_E;
    });
    std::ifstream solid("solid.u32",std::ios::binary),ids("digit.u8",std::ios::binary);
    uint by_id[4]={};
    for(uint j=0;j<count;j++){
        uint i;uchar k;
        insist(bool(solid.read((char*)&i,4))&&bool(ids.read((char*)&k,1))&&k<4&&i<lbm.get_N()&&lbm.flags[i]==0,"Invalid or duplicate solid.");
        lbm.flags[i]=tag[k];lbm.u.x[i]=0.f;by_id[k]++;
    }
    insist(solid.peek()==std::char_traits<char>::eof()&&ids.peek()==std::char_traits<char>::eof(),"Unexpected mask length.");
    insist(by_id[0]==6400u&&by_id[1]==7680u&&by_id[2]==6400u&&by_id[3]==(year==2026u?7680u:3840u),"Incorrect bar count.");
    std::ofstream log("history.csv");
    std::ofstream frames("vorticity.u8",std::ios::binary),lastslice("slice.f32",std::ios::binary);
    log<<"step,t_s,drag_N,digit1_N,digit2_N,digit3_N,digit4_N,Fy_N,Fz_N,peak_abs_ux_over_U,mean_rho_slice\n"<<std::setprecision(10);
    const ulong off=slab*zp;
    const uint first=steps==54000u?42000u:75u;
    std::vector<float> slice(slab);
    lbm.run(0u,steps);
    for(uint t=stride;t<=steps;t+=stride){
        lbm.run(stride,steps);
        double fx[4],drag=0,fy=0,fz=0;
        for(uint k=0;k<4;k++){
            const float3 F=lbm.object_force(tag[k]);
            insist(std::isfinite(F.x)&&std::isfinite(F.y)&&std::isfinite(F.z),"Invalid digit force.");
            fx[k]=-units.si_F(F.x);drag+=fx[k];fy+=units.si_F(F.y);fz+=units.si_F(F.z);
        }
        lbm.update_fields();
        d.u.read_from_device(off,slab);
        d.rho.read_from_device(off,slab);
        double sum=0;uint fluid=0;float peak=0.f;
        for(ulong j=0;j<slab;j++){
            const ulong i=off+j;
            if(lbm.flags[i]&TYPE_S){slice[j]=0;continue;}
            const float ax=-lbm.u.x[i]/ul,r=lbm.rho[i];
            insist(std::isfinite(ax)&&std::abs(ax)<5.f&&r>.5f&&r<1.5f,"Invalid sampled density or velocity.");
            slice[j]=ax;peak=std::max(peak,std::abs(ax));sum+=r;fluid++;
        }
        if(t==steps)lastslice.write((char*)slice.data(),slab*4);
        if(t>=first)save_volume(lbm,frames,t==steps);
        log<<t<<','<<units.si_t(t)<<','<<drag;
        for(const auto f:fx)log<<','<<f;
        log<<','<<fy<<','<<fz<<','<<peak<<','<<sum/fluid<<std::endl;
        insist(log.good(),"Unable to write force history.");
    }
    frames.close();log.close();lastslice.close();
    insist(frames.good()&&log.good()&&lastslice.good(),"Output failed.");
    std::ofstream("complete.txt")<<steps<<"\n";
}
