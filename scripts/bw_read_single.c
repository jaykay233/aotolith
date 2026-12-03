#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){
    const size_t N = 1600UL*1024*1024; // 1.6 GB, the dense core
    unsigned char *a = aligned_alloc(64, N);
    if(!a){printf("oom\n");return 1;}
    memset(a, 1, N);
    volatile unsigned long s = 0;
    for(int r=0;r<3;r++){
        double t0=now();
        for(size_t i=0;i<N;i+=64) s += a[i];
        double dt=now()-t0;
        printf("read %zu MB in %.3f s = %.2f GB/s\n", N>>20, dt, (double)N/dt/1e9);
    }
    // memcpy bandwidth (what an expert copy actually costs)
    unsigned char *b = aligned_alloc(64, N/4);
    for(int r=0;r<3;r++){
        double t0=now();
        memcpy(b,a,N/4);
        double dt=now()-t0;
        printf("memcpy %zu MB in %.3f s = %.2f GB/s (R+W %.2f)\n",(N/4)>>20,dt,(double)(N/4)/dt/1e9,2.0*(N/4)/dt/1e9);
    }
    (void)s;
    return 0;
}
