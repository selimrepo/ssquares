#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
const char* src=R"CLC(
typedef struct { float x,y,a,pad; } Square;
typedef struct { int i,j; } Pair;
__kernel void contact_gradient(__global const Square*q,__global const Pair*p,const int count,const float penalty,__global float8*out){
 int k=get_global_id(0);if(k>=count)return;Pair ij=p[k];Square a=q[ij.i],b=q[ij.j];float dx=b.x-a.x,dy=b.y-a.y;
 float best=INFINITY,nx=0,ny=0,da=0,db=0;
 for(int z=0;z<4;++z){float phi=z==0?a.a:(z==1?a.a+1.57079632679f:(z==2?b.a:b.a+1.57079632679f));float c=cos(phi),s=sin(phi),v=dx*c+dy*s;
 float aa=a.a-phi,bb=b.a-phi,ca=cos(aa),sa=sin(aa),cb=cos(bb),sb=sin(bb);
 float ra=.5f*(fabs(ca)+fabs(sa)),rb=.5f*(fabs(cb)+fabs(sb)),dep=ra+rb-fabs(v);
 if(dep<best){best=dep;float sign=v>=0?1.0f:-1.0f;nx=sign*c;ny=sign*s;
 da=.5f*(-sa*(ca>=0?1.0f:-1.0f)+ca*(sa>=0?1.0f:-1.0f));
 db=.5f*(-sb*(cb>=0?1.0f:-1.0f)+cb*(sb>=0?1.0f:-1.0f));}}
 float8 r=(float8)(0.0f);if(best>0){float f=2*penalty*best;r.s0=penalty*best*best;r.s1=-f*nx;r.s2=-f*ny;r.s3=f*da;r.s4=f*nx;r.s5=f*ny;r.s6=f*db;r.s7=best;}out[k]=r;
})CLC";
struct Runtime {
 cl_context ctx=nullptr;cl_command_queue queue=nullptr;cl_program program=nullptr;cl_kernel kernel=nullptr;cl_device_id dev=nullptr;
 static void check(cl_int e,const char*w){if(e!=CL_SUCCESS)throw std::runtime_error(std::string("OpenCL ")+w+" error "+std::to_string(e));}
 Runtime(){cl_uint n=0;check(clGetPlatformIDs(0,nullptr,&n),"platform query");if(!n)throw std::runtime_error("No OpenCL platform");std::vector<cl_platform_id>ps(n);check(clGetPlatformIDs(n,ps.data(),nullptr),"platform list");for(auto p:ps)if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&dev,nullptr)==CL_SUCCESS)break;if(!dev)throw std::runtime_error("No OpenCL GPU device");cl_int e=0;ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&e);check(e,"context");queue=clCreateCommandQueue(ctx,dev,0,&e);check(e,"queue");program=clCreateProgramWithSource(ctx,1,&src,nullptr,&e);check(e,"program");e=clBuildProgram(program,1,&dev,"",nullptr,nullptr);if(e!=CL_SUCCESS){std::size_t z=0;clGetProgramBuildInfo(program,dev,CL_PROGRAM_BUILD_LOG,0,nullptr,&z);std::string log(z,' ');clGetProgramBuildInfo(program,dev,CL_PROGRAM_BUILD_LOG,z,log.data(),nullptr);throw std::runtime_error("Kernel build: "+log);}kernel=clCreateKernel(program,"contact_gradient",&e);check(e,"kernel");}
 ~Runtime(){if(kernel)clReleaseKernel(kernel);if(program)clReleaseProgram(program);if(queue)clReleaseCommandQueue(queue);if(ctx)clReleaseContext(ctx);}
};
}
extern "C" bool ssq_opencl_contact_gradient(const double*xyz,int n,const int*ij,std::size_t count,double penalty,double*energy,double*gradient,double*max_pen){
 if(!count){*energy=0;*max_pen=0;return true;}static std::mutex mutex;static Runtime*rt=nullptr;std::lock_guard<std::mutex>guard(mutex);
 cl_mem qb=nullptr,pb=nullptr,ob=nullptr;
 try{if(!rt)rt=new Runtime();std::vector<cl_float4>q((std::size_t)n);for(int i=0;i<n;++i){q[i].s[0]=(float)xyz[3*i];q[i].s[1]=(float)xyz[3*i+1];q[i].s[2]=(float)xyz[3*i+2];q[i].s[3]=0;}
 std::vector<cl_int2>p(count);for(std::size_t k=0;k<count;++k){p[k].s[0]=ij[2*k];p[k].s[1]=ij[2*k+1];}std::vector<cl_float8>out(count);cl_int e=0;
 qb=clCreateBuffer(rt->ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,q.size()*sizeof(cl_float4),q.data(),&e);Runtime::check(e,"square buffer");
 pb=clCreateBuffer(rt->ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,p.size()*sizeof(cl_int2),p.data(),&e);Runtime::check(e,"pair buffer");
 ob=clCreateBuffer(rt->ctx,CL_MEM_WRITE_ONLY,out.size()*sizeof(cl_float8),nullptr,&e);Runtime::check(e,"gradient buffer");
 int c=(int)count;float pen=(float)penalty;Runtime::check(clSetKernelArg(rt->kernel,0,sizeof(qb),&qb),"arg0");Runtime::check(clSetKernelArg(rt->kernel,1,sizeof(pb),&pb),"arg1");Runtime::check(clSetKernelArg(rt->kernel,2,sizeof(c),&c),"arg2");Runtime::check(clSetKernelArg(rt->kernel,3,sizeof(pen),&pen),"arg3");Runtime::check(clSetKernelArg(rt->kernel,4,sizeof(ob),&ob),"arg4");
 std::size_t global=count;Runtime::check(clEnqueueNDRangeKernel(rt->queue,rt->kernel,1,nullptr,&global,nullptr,0,nullptr,nullptr),"enqueue");Runtime::check(clEnqueueReadBuffer(rt->queue,ob,CL_TRUE,0,out.size()*sizeof(cl_float8),out.data(),0,nullptr,nullptr),"readback");
 *energy=0;*max_pen=0;for(std::size_t k=0;k<count;++k){auto&v=out[k];int i=p[k].s[0],j=p[k].s[1];*energy+=v.s[0];*max_pen=std::max(*max_pen,(double)v.s[7]);gradient[3*i]+=v.s[1];gradient[3*i+1]+=v.s[2];gradient[3*i+2]+=v.s[3];gradient[3*j]+=v.s[4];gradient[3*j+1]+=v.s[5];gradient[3*j+2]+=v.s[6];}
 clReleaseMemObject(ob);clReleaseMemObject(pb);clReleaseMemObject(qb);return true;
 }catch(...){if(ob)clReleaseMemObject(ob);if(pb)clReleaseMemObject(pb);if(qb)clReleaseMemObject(qb);return false;}
}
