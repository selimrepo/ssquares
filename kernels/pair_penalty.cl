// OpenCL SAT pair-penetration diagnostic kernel.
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
