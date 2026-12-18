// Single token, 32 index heads, 128 components. A block covers 8 original positions.
// A compact row stores the original position so the radix selector needs no remap pass.
template<int LOAD, bool PACK, bool MAXIMA>
__device__ __forceinline__ void score_ex(const float *q, const __nv_bfloat16 *k, const float *w,
                                         void *out, const int *vis, int n, const int *ids, uint2 *maxima) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, bid = PACK ? ids[blockIdx.x] : (int)blockIdx.x;
  int s = bid * 8 + warp;
  bool valid = bid >= 0 && s < n && s < *vis;
  __shared__ float vals[8];
  __shared__ float4 qs[LOAD == 2 ? 1024 : 1];
  if constexpr (LOAD == 2) {
    for (int j = threadIdx.x; j < 1024; j += 256) qs[j] = ((const float4*)q)[j];
    __syncthreads();
  }
  float tot = -INFINITY;
  if (valid) {
    const __nv_bfloat16 *kr = k + (size_t)s * 128 + lane * 4;
    float kv[4];
    if constexpr (LOAD == 0) {
      for (int j=0;j<4;j++) kv[j] = __bfloat162float(kr[j]);
    } else {
      uint2 u = *(const uint2*)kr;
      kv[0] = __bfloat162float(__ushort_as_bfloat16(u.x));
      kv[1] = __bfloat162float(__ushort_as_bfloat16(u.x >> 16));
      kv[2] = __bfloat162float(__ushort_as_bfloat16(u.y));
      kv[3] = __bfloat162float(__ushort_as_bfloat16(u.y >> 16));
    }
    tot = 0.f;
#pragma unroll 4
    for (int h=0;h<32;h++) {
      float4 a;
      if constexpr (LOAD == 2) a = qs[h*32+lane];
      else if constexpr (LOAD == 1) a = ((const float4*)q)[h*32+lane];
      else { const float *v=q+h*128+lane*4; a=make_float4(v[0],v[1],v[2],v[3]); }
      float d = a.x*kv[0]+a.y*kv[1]+a.z*kv[2]+a.w*kv[3];
      tot += fmaxf(warp_sum(d),0.f)*w[h];
    }
  }
  if (lane == 0) {
    if constexpr (PACK) ((uint2*)out)[blockIdx.x*8+warp] = make_uint2(tk_key(tot), valid ? s : 0);
    else if (s < n) ((float*)out)[s] = tot;
    if constexpr (MAXIMA) vals[warp] = tot;
  }
  if constexpr (MAXIMA) {
    __syncthreads();
    if (!threadIdx.x) {
      float best = -INFINITY;
      for (int j=0;j<8;j++) best = fmaxf(best,vals[j]);
      maxima[bid] = make_uint2(tk_key(bid == (n-1)/8 ? INFINITY : best),bid);
    }
  }
}
#define IDX_EX(NAME,L,P,M) extern "C" __global__ void NAME(const float *q,const __nv_bfloat16 *k,const float *w,void *out,const int *vis,int n,const int *ids,uint2 *maxima) {score_ex<L,P,M>(q,k,w,out,vis,n,ids,maxima);}
IDX_EX(ix_gather,0,true,false)
IDX_EX(ix_vec,1,false,false)
IDX_EX(ix_shared,2,false,false)
IDX_EX(ix_max,0,false,true)
IDX_EX(ix_vec_max,1,false,true)
IDX_EX(ix_shared_max,2,false,true)
IDX_EX(ix_vec_gather,1,true,false)
IDX_EX(ix_shared_gather,2,true,false)
#undef IDX_EX

// Approximate track. One warp computes 16 keys against all 32 heads with FP32 accumulation.
#include <mma.h>
extern "C" __global__ void ix_tc(const float *q,const __nv_bfloat16 *k,const float *w,void *out,const int *vis,int n,const int *ids,uint2 *maxima) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  __shared__ __align__(32) __nv_bfloat16 qh[4096];
  __shared__ __align__(32) float dots[4][512];
  const int warp=threadIdx.x/32, lane=threadIdx.x%32;
  for(int j=threadIdx.x;j<4096;j+=128) qh[j]=__float2bfloat16(q[j]);
  __syncthreads();
  int row=(blockIdx.x*4+warp)*16;
  if(row>=n)return;
  if(row+16>n) {
    float best=-INFINITY;
    for(int s=row;s<n;s++) {
      float tot=0;
      for(int h=0;h<32;h++) {
        float d=0;
        for(int j=0;j<4;j++)d+=q[h*128+lane*4+j]*__bfloat162float(k[s*128+lane*4+j]);
        tot+=fmaxf(warp_sum(d),0.f)*w[h];
      }
      if(lane==0) {
        float val=s<*vis?tot:-INFINITY;
        ((float*)out)[s]=val;
        if(maxima){
          best=fmaxf(best,val);
          if(s%8==7 || s==n-1) {
            maxima[s/8]=make_uint2(tk_key(s==n-1?INFINITY:best),s/8);
            best=-INFINITY;
          }
        }
      }
    }
    return;
  }
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[2];
  wmma::fill_fragment(acc[0],0.f);
  wmma::fill_fragment(acc[1],0.f);
#pragma unroll
  for(int j=0;j<128;j+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
    wmma::load_matrix_sync(a,k+row*128+j,128);
#pragma unroll
    for(int h=0;h<2;h++){
      wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b;
      wmma::load_matrix_sync(b,qh+h*2048+j,128);
      wmma::mma_sync(acc[h],a,b,acc[h]);
    }
  }
  for(int h=0;h<2;h++) wmma::store_matrix_sync(dots[warp]+16*h,acc[h],32,wmma::mem_row_major);
  __syncwarp();
  if(lane<16){
    float tot=0;
    for(int h=0;h<32;h++)tot+=fmaxf(0.f,dots[warp][lane*32+h])*w[h];
    float val=row+lane<*vis?tot:-INFINITY;
    ((float*)out)[row+lane]=val;
    if(maxima){
      for(int i=4;i;i>>=1) val=fmaxf(val,__shfl_xor_sync(0xffff,val,i,8));
      int bid=(row+lane)/8;
      if(lane%8==0) maxima[bid]=make_uint2(tk_key(bid==(n-1)/8?INFINITY:val),bid);
    }
  }
#endif
}

// Same score arithmetic as ix_tc. The last block handles a partial tile
// alone and reduces its own one or two block maxima. Pad each WMMA output
// row by four floats to reduce bank conflicts while reading across rows.
extern "C" __global__ void ix_tc_parallel(const float *q,const __nv_bfloat16 *k,const float *w,void *out,const int *vis,int n,const int *ids,uint2 *maxima) {
#if __CUDA_ARCH__ >= 800
  using namespace nvcuda;
  const int warp=threadIdx.x/32, lane=threadIdx.x%32;
  const int tail=n&~15;
  if (blockIdx.x*64>=tail) {
    __shared__ float partial[16];
    for(int j=warp;j<16;j+=4) {
      const int s=tail+j;
      float val=-INFINITY;
      if(s<n && s<*vis) {
        val=0.f;
        for(int h=0;h<32;h++) {
          float d=0.f;
          for(int i=0;i<4;i++) d+=q[h*128+lane*4+i]*__bfloat162float(k[s*128+lane*4+i]);
          val+=fmaxf(warp_sum(d),0.f)*w[h];
        }
      }
      if(lane==0) {
        partial[j]=val;
        if(s<n)((float*)out)[s]=val;
      }
    }
    __syncthreads();
    if(maxima && threadIdx.x<2 && tail+8*threadIdx.x<n){
      int bid=tail/8+threadIdx.x;
      float best=-INFINITY;
      for(int i=0;i<8;i++)best=fmaxf(best,partial[threadIdx.x*8+i]);
      maxima[bid]=make_uint2(tk_key(bid==(n-1)/8?INFINITY:best),bid);
    }
    return;
  }
  __shared__ __align__(32) __nv_bfloat16 qh[4096];
  __shared__ __align__(32) float dots[4][576];
  for(int j=threadIdx.x;j<4096;j+=128) qh[j]=__float2bfloat16(q[j]);
  __syncthreads();
  int row=(blockIdx.x*4+warp)*16;
  if(row>=tail)return;
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[2];
  wmma::fill_fragment(acc[0],0.f);
  wmma::fill_fragment(acc[1],0.f);
#pragma unroll
  for(int j=0;j<128;j+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
    wmma::load_matrix_sync(a,k+row*128+j,128);
#pragma unroll
    for(int h=0;h<2;h++){
      wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b;
      wmma::load_matrix_sync(b,qh+h*2048+j,128);
      wmma::mma_sync(acc[h],a,b,acc[h]);
    }
  }
  for(int h=0;h<2;h++) wmma::store_matrix_sync(dots[warp]+16*h,acc[h],36,wmma::mem_row_major);
  __syncwarp();
  if(lane<16){
    float tot=0;
    for(int h=0;h<32;h++)tot+=fmaxf(0.f,dots[warp][lane*36+h])*w[h];
    float val=row+lane<*vis?tot:-INFINITY;
    ((float*)out)[row+lane]=val;
    if(maxima){
      for(int i=4;i;i>>=1) val=fmaxf(val,__shfl_xor_sync(0xffff,val,i,8));
      int bid=(row+lane)/8;
      if(lane%8==0) maxima[bid]=make_uint2(tk_key(bid==(n-1)/8?INFINITY:val),bid);
    }
  }
#endif
}
