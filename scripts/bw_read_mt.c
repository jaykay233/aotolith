#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static unsigned char *g_a; static size_t g_n; static size_t g_chunk;
static void *work(void *p){
    long id=(long)p; volatile unsigned long s=0;
    const size_t step=64;
    for(size_t i=id*g_chunk;i<(id+1)*g_chunk;i+=step) s+=g_a[i];
    return (void*)s;
}
int main(int argc,char**argv){
    int T=argc>1?atoi(argv[1]):8;
    g_n=1600UL*1024*1024; g_chunk=g_n/T;
    g_a=aligned_alloc(64,g_n); if(!g_a){printf("oom\n");return 1;}
    memset(g_a,1,g_n);
    pthread_t th[16];
    for(int r=0;r<3;r++){
        double t0=now();
        for(int i=0;i<T;i++) pthread_create(&th[i],0,work,(void*)(long)i);
        for(int i=0;i<T;i++) pthread_join(th[i],0);
        double dt=now()-t0;
        printf("%2d threads: %.2f GB/s\n", T, (double)g_n/dt/1e9);
    }
    return 0;
}
