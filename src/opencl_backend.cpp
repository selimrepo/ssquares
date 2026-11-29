// Optional OpenCL pair-energy probe. The production optimizer uses the
// deterministic OpenMP contact/gradient path; this backend is a GPU cross-check
// kernel for batched SAT overlap energy and is kept isolated from solver state.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
const char* source=R"CLC(
__kernel void pair_penalty(__global const float4* q, const int n, __global float* out) {
  int k=get_global_id(0), total=n*(n-1)/2; if(k>=total) return;
  int i=0, rem=k;
  while(rem >= n-i-1) { rem-=n-i-1; ++i; }
  int j=i+1+rem;
  float4 a=q[i], b=q[j]; float dx=b.x-a.x, dy=b.y-a.y;
  float best=1.0e20f;
  for(int z=0;z<4;++z) {
    float phi=(z==0?a.z:(z==1?a.z+1.57079632679f:(z==2?b.z:b.z+1.57079632679f)));
    float ax=cos(phi), ay=sin(phi);
    float da=a.z-phi, db=b.z-phi;
    float ra=0.5f*(fabs(cos(da))+fabs(sin(da)));
    float rb=0.5f*(fabs(cos(db))+fabs(sin(db)));
    float dep=ra+rb-fabs(dx*ax+dy*ay);
    best=fmin(best,dep);
  }
  out[k]=best>0.0f?best*best:0.0f;
}
)CLC";
}
extern "C" double ssq_opencl_pair_penalty(const double* xytheta,int n) {
  if(n<2) return 0.0;
  cl_int err=CL_SUCCESS; cl_uint np=0;
  err=clGetPlatformIDs(0,nullptr,&np); if(err!=CL_SUCCESS||np==0) throw std::runtime_error("OpenCL platform unavailable");
  std::vector<cl_platform_id> ps(np); clGetPlatformIDs(np,ps.data(),nullptr);
  cl_device_id dev=nullptr;
  for(auto p:ps) if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&dev,nullptr)==CL_SUCCESS) break;
  if(!dev) throw std::runtime_error("OpenCL GPU unavailable");
  cl_context ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&err);
  if(err!=CL_SUCCESS) throw std::runtime_error("OpenCL context creation failed");
  cl_command_queue q=clCreateCommandQueue(ctx,dev,0,&err);
  cl_program prog=clCreateProgramWithSource(ctx,1,&source,nullptr,&err);
  err=clBuildProgram(prog,1,&dev,"",nullptr,nullptr);
  if(err!=CL_SUCCESS) { clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx); throw std::runtime_error("OpenCL kernel build failed"); }
  cl_kernel ker=clCreateKernel(prog,"pair_penalty",&err);
  std::vector<cl_float4> data(static_cast<std::size_t>(n));
  for(int i=0;i<n;++i) { data[i].s[0]=static_cast<float>(xytheta[3*i]); data[i].s[1]=static_cast<float>(xytheta[3*i+1]); data[i].s[2]=static_cast<float>(xytheta[3*i+2]); data[i].s[3]=0; }
  const std::size_t count=static_cast<std::size_t>(n)*(n-1)/2;
  std::vector<float> out(count);
  cl_mem qb=clCreateBuffer(ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,data.size()*sizeof(cl_float4),data.data(),&err);
  cl_mem ob=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,out.size()*sizeof(float),nullptr,&err);
  clSetKernelArg(ker,0,sizeof(qb),&qb); clSetKernelArg(ker,1,sizeof(n),&n); clSetKernelArg(ker,2,sizeof(ob),&ob);
  const std::size_t global=count;
  clEnqueueNDRangeKernel(q,ker,1,nullptr,&global,nullptr,0,nullptr,nullptr);
  clEnqueueReadBuffer(q,ob,CL_TRUE,0,out.size()*sizeof(float),out.data(),0,nullptr,nullptr);
  double sum=0; for(float v:out) sum+=v;
  clReleaseMemObject(ob); clReleaseMemObject(qb); clReleaseKernel(ker); clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
  return sum;
}
