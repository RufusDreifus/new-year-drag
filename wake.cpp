// Scalar volume rendering of a measured 3-D velocity crop, for a camera upstream of the sign.
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <cstdint>
#include <omp.h>
using namespace std;
struct Vec {float x,y,z;};
struct RGBA {float r,g,b,a;};
// Input is (uz-index,uy-index,ux-index,component x/y/z), normalized by freestream.
// One pass of the 1-2-1 binomial filter along each axis for display. No force data is filtered.
extern "C" void curlmag(const Vec *v, float *s,int nx,int ny,int nz,float U,float dx){
    int plane=nx*ny,N=nx*ny*nz;
    vector<Vec> a(N),b(N);
    const Vec *src=v;
    for(int dir:{1,nx,plane}){
        Vec* dst=dir==nx?b.data():a.data();
        #pragma omp parallel for schedule(static)
        for(int i=dir;i<N-dir;i++){
            dst[i]={(src[i-dir].x+2*src[i].x+src[i+dir].x)*.25f,
                    (src[i-dir].y+2*src[i].y+src[i+dir].y)*.25f,
                    (src[i-dir].z+2*src[i].z+src[i+dir].z)*.25f};
        }
        src=dst;
    }
    const float scale=.5f*U/dx;
    fill_n(s,N,0.f);
    #pragma omp parallel for schedule(static)
    for(int z=2;z<nz-2;z++)for(int y=2;y<ny-2;y++){
        for(int x=2;x<nx-2;x++){
            int i=(z*ny+y)*nx+x;
            const auto wx=(src[i+nx].z-src[i-nx].z)-(src[i+plane].y-src[i-plane].y);
            const auto wy=(src[i+plane].x-src[i-plane].x)-(src[i+1].z-src[i-1].z);
            const auto wz=(src[i+1].y-src[i-1].y)-(src[i+nx].x-src[i-nx].x);
            s[i]=sqrtf(wx*wx+wy*wy+wz*wz)*scale;
        }
    }
}
inline float interp(float a,float b,float w){return a+w*(b-a);}
inline float tri(const float* p, int dy, int dz,float x,float y,float z){
    float a=interp(p[0],p[1],x),b=interp(p[dy],p[dy+1],x);
    p+=dz;
    float c=interp(p[0],p[1],x),d=interp(p[dy],p[dy+1],x);
    return interp(interp(a,b,y),interp(c,d,y),z);
}
// Camera looks in direction -(cos(a)cos(b),sin(a)cos(b),sin(b)). Skip empty bricks.
extern "C" void trace(const float *s, int nx,int ny,int nz,float H,float x0,
                      int W,int L,float ppm,float xc,float yc,float a,float b,
                      const RGBA *lut,float maxw, uint8_t* out){
    constexpr int BK=4; int bx=(nx+3)/BK,by=(ny+3)/BK,bz=(nz+3)/BK;
    vector<uint8_t> nonempty(bx*by*bz,0);
    float cutoff=0; for(int i=1;i<=1023;i++){if(lut[i].a>0)break;cutoff=i*maxw/1023;}
    const float ca=cosf(a),sa=sinf(a),cb=cosf(b),sb=sinf(b);
    const float sy=sa/ca,sz=sb/(ca*cb),res=H/ppm,scl=1023/maxw;
    // Include one upper corner in the test for trilinear interpolation.
    #pragma omp parallel for schedule(static)
    for(int k=0;k<bz;k++)for(int j=0;j<by;j++)for(int i=0;i<bx;i++){
        float peak=0;
        for(int z=k*BK;z<min(nz,k*BK+BK+1);z++)for(int y=j*BK;y<min(ny,j*BK+BK+1);y++)
            for(int x=i*BK;x<min(nx,i*BK+BK+1);x++)peak=max(peak,s[(z*ny+y)*nx+x]);
        nonempty[(k*by+j)*bx+i]=peak>cutoff;
    }
    float ds=.74f,step=ds*ca*cb;
    #pragma omp parallel for schedule(dynamic,8)
    for(int row=0;row<L;row++){
        float top=(yc-row-.5f)*res;
        for(int col=0;col<W;col++){
            float side=(col+.5f-xc)*res;
            // Relative to rear face x=0. Cross the plane of the rear face first.
            float y=side/ca+.5f*(ny-1),z=top/cb+side*sa*sb/(ca*cb)+.5f*(nz-1);
            const float X=x0-.5f;
            float t0=max(1.51f,max((y-(ny-2.01f))/sy,(z-(nz-2.01f))/sz));
            const float t1=min(X-1.01f,min((y-1.01f)/sy,(z-1.01f)/sz));
            Vec c={0,0,0}; float T=1;
            for(float t=t0;t<t1 && T>.012f;t+=step){
                float fx=X-t,fy=y-sy*t,fz=z-sz*t;
                int ix=int(fx),iy=int(fy),iz=int(fz);
                if(!nonempty[((iz/BK)*by+iy/BK)*bx+ix/BK]){
                    float skip=min(fx-(ix/BK)*BK,min((fy-(iy/BK)*BK)/sy,(fz-(iz/BK)*BK)/sz));
                    t+=int(skip/step)*step;
                    continue;
                }
                const float* p=s+(iz*ny+iy)*nx+ix;
                float omega=tri(p,nx,nx*ny,fx-ix,fy-iy,fz-iz);
                if(omega<=cutoff) continue;
                auto color=lut[min(1023,int(omega*scl))];
                float opacity=ds*color.a;
                float weight=T*opacity;
                c.x+=weight*color.r;c.y+=weight*color.g;c.z+=weight*color.b;
                T*=1-opacity;
            }
            auto q=out+3*(row*W+col);
            q[0]=min(255.f,c.x); q[1]=min(255.f,c.y); q[2]=min(255.f,c.z);
        }
    }
}
