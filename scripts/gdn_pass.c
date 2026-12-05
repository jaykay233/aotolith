#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <riscv_vector.h>
#define SV 128
static double now_s(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (double)t.tv_sec+(double)t.tv_nsec*1e-9;}
static inline float dot_rvv(const float*x,const float*y){
    size_t vl=__riscv_vsetvlmax_e32m8();
    vfloat32m8_t s=__riscv_vfmv_v_f_f32m8(0.0f,vl);
    for(int i=0;i<SV;i+=(int)vl){vl=__riscv_vsetvl_e32m8(SV-i);
        s=__riscv_vfmacc_vv_f32m8_tu(s,__riscv_vle32_v_f32m8(x+i,vl),__riscv_vle32_v_f32m8(y+i,vl),vl);}
    vl=__riscv_vsetvlmax_e32m8();
    vfloat32m1_t v=__riscv_vfmv_v_f_f32m1(0.0f,1);
    v=__riscv_vfredusum_vs_f32m8_f32m1(s,v,vl);
    return __riscv_vfmv_f_s_f32m1_f32(v);
}
static inline float dot_m4(const float*x,const float*y){
    size_t vl=__riscv_vsetvlmax_e32m4();
    vfloat32m4_t s=__riscv_vfmv_v_f_f32m4(0.0f,vl);
    for(int i=0;i<SV;i+=(int)vl){vl=__riscv_vsetvl_e32m4(SV-i);
        s=__riscv_vfmacc_vv_f32m4_tu(s,__riscv_vle32_v_f32m4(x+i,vl),__riscv_vle32_v_f32m4(y+i,vl),vl);}
    vl=__riscv_vsetvlmax_e32m4();
    vfloat32m1_t v=__riscv_vfmv_v_f_f32m1(0.0f,1);
    v=__riscv_vfredusum_vs_f32m4_f32m1(s,v,vl);
    return __riscv_vfmv_f_s_f32m1_f32(v);
}
int main(int argc,char**argv){
    int it=argc>1?atoi(argv[1]):2000;
    float*S=aligned_alloc(64,SV*SV*4),k[SV],q[SV],delta[SV];
    for(int i=0;i<SV*SV;i++)S[i]=(float)((i*37)%101-50)*1e-4f;
    for(int i=0;i<SV;i++){k[i]=(float)((i*11)%29-14)*1e-4f;q[i]=(float)((i*7)%23-11)*1e-4f;}
    volatile float sink=0;
    double t;
    t=now_s(); for(int r=0;r<it;r++){ for(int i=0;i<SV*SV;){size_t vl=__riscv_vsetvl_e32m8(SV*SV-i);
        __riscv_vse32_v_f32m8(S+i,__riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(S+i,vl),0.999f,vl),vl);i+=(int)vl;}}
    t=now_s()-t; printf("scale pass       %7.2f us\n",t/it*1e6);
    t=now_s(); for(int r=0;r<it;r++){float a=0;for(int j=0;j<SV;j++)a+=dot_rvv(&S[j*SV],k);sink+=a;}
    t=now_s()-t; printf("delta dots m8    %7.2f us\n",t/it*1e6);
    t=now_s(); for(int r=0;r<it;r++){float a=0;for(int j=0;j<SV;j++)a+=dot_m4(&S[j*SV],k);sink+=a;}
    t=now_s()-t; printf("delta dots m4    %7.2f us\n",t/it*1e6);
    t=now_s(); for(int r=0;r<it;r++){for(int j=0;j<SV;j++)delta[j]=(float)j*1e-3f;
        for(int j=0;j<SV;j++){float*row=&S[j*SV];for(int i=0;i<SV;){size_t vl=__riscv_vsetvl_e32m8(SV-i);
        __riscv_vse32_v_f32m8(row+i,__riscv_vfmadd_vf_f32m8(__riscv_vle32_v_f32m8(k+i,vl),delta[j],__riscv_vle32_v_f32m8(row+i,vl),vl),vl);i+=(int)vl;}}}
    t=now_s()-t; printf("outer update     %7.2f us\n",t/it*1e6);
    t=now_s(); for(int r=0;r<it;r++){float a=0;for(int j=0;j<SV;j++)a+=dot_rvv(&S[j*SV],q);sink+=a;}
    t=now_s()-t; printf("attn dots m8     %7.2f us\n",t/it*1e6);
    printf("sink %f\n",(double)sink);
    return 0;
}
